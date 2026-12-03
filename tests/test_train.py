"""tests/test_train.py —— 训练/验证组件的单元测试

这些测试用**极小的合成数据**（16 张随机图）与**极小的模型**跑，
目的是在几秒内验证"训练的每个零件都接对了"，而不是验证效果。

为什么不能只靠"跑一次真训练看看"：
    真训练跑 1 小时才结束，中途出错才发现；而这些测试 2 秒就能告诉你
    "优化器没分组""评估模式没切换""run 目录会被覆盖"。

覆盖点：
    * 优化器：参数分组（BN/bias 不做 weight decay）、拒绝未知优化器
    * 调度器：cosine 可用、未知类型报错
    * 损失函数：label_smoothing 默认 0
    * 训练一步：返回结构、准确率范围、参数确实被更新
    * 评估：不更新参数、会切到 eval 模式
    * 命令行覆盖：只允许运行控制类参数，不允许改 lr
    * run 目录：同名不覆盖
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.train import (
    _apply_overrides,
    build_criterion,
    build_optimizer,
    build_parser,
    build_scheduler,
    create_run_dir,
    evaluate,
    train_one_epoch,
)

TRAIN_CFG = {
    "epochs": 3,
    "batch_size": 8,
    "optimizer": "sgd",
    "lr": 0.1,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 5e-4,
    "weight_decay_on_bn_bias": False,
    "schedule": "cosine",
    "label_smoothing": 0.0,
}


def tiny_model() -> nn.Module:
    """一个小到能在 CPU 上瞬间跑完的模型（仍然含 BN，以便测试参数分组）。"""
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True),
        nn.BatchNorm2d(8),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10),
    )


def tiny_loader(n: int = 16, batch_size: int = 8, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(n, 3, 32, 32, generator=generator)
    targets = torch.randint(0, 10, (n,), generator=generator)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size)


# ---------------------------------------------------------------------------
# 优化器
# ---------------------------------------------------------------------------
class TestBuildOptimizer:
    def test_returns_sgd_with_two_param_groups(self) -> None:
        optimizer = build_optimizer(tiny_model(), TRAIN_CFG)
        assert isinstance(optimizer, torch.optim.SGD)
        assert len(optimizer.param_groups) == 2

    def test_bn_and_bias_are_not_weight_decayed(self) -> None:
        """协议 §5：weight decay 只作用于权重矩阵。

        BN 的 γ/β 与偏置是 1 维张量，必须落在 weight_decay=0 的那一组。
        """
        model = tiny_model()
        optimizer = build_optimizer(model, TRAIN_CFG)

        decay_wds = [g["weight_decay"] for g in optimizer.param_groups]
        assert sorted(decay_wds) == [0.0, pytest.approx(5e-4)]

        # 逐一检查：1 维参数必须在 wd=0 的组里
        no_decay_group = min(optimizer.param_groups, key=lambda g: g["weight_decay"])
        for param in no_decay_group["params"]:
            assert param.ndim <= 1, "多维参数被错误地放进了不衰减组"

        # BN 权重确实在 no_decay 组
        bn_weight = model[1].weight
        assert any(p is bn_weight for p in no_decay_group["params"])

    def test_momentum_and_nesterov_from_config(self) -> None:
        optimizer = build_optimizer(tiny_model(), TRAIN_CFG)
        assert optimizer.param_groups[0]["momentum"] == pytest.approx(0.9)
        assert optimizer.param_groups[0]["nesterov"] is True

    def test_unknown_optimizer_raises(self) -> None:
        cfg = {**TRAIN_CFG, "optimizer": "adam"}
        with pytest.raises(ValueError, match="只实现了 sgd"):
            build_optimizer(tiny_model(), cfg)


class TestBuildScheduler:
    def test_cosine(self) -> None:
        optimizer = build_optimizer(tiny_model(), TRAIN_CFG)
        scheduler = build_scheduler(optimizer, TRAIN_CFG)
        assert scheduler is not None
        # cosine 到 0：走完 3 个 epoch 后学习率应接近 0
        for _ in range(3):
            optimizer.step()
            scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-4)

    def test_none(self) -> None:
        optimizer = build_optimizer(tiny_model(), TRAIN_CFG)
        assert build_scheduler(optimizer, {**TRAIN_CFG, "schedule": "none"}) is None

    def test_unknown_raises(self) -> None:
        optimizer = build_optimizer(tiny_model(), TRAIN_CFG)
        with pytest.raises(ValueError, match="未知的 schedule"):
            build_scheduler(optimizer, {**TRAIN_CFG, "schedule": "step"})


class TestCriterion:
    def test_default_no_label_smoothing(self) -> None:
        criterion = build_criterion(TRAIN_CFG)
        assert isinstance(criterion, nn.CrossEntropyLoss)
        assert criterion.label_smoothing == pytest.approx(0.0)

    def test_label_smoothing_read_from_config(self) -> None:
        criterion = build_criterion({**TRAIN_CFG, "label_smoothing": 0.1})
        assert criterion.label_smoothing == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 训练与评估
# ---------------------------------------------------------------------------
class TestTrainOneEpoch:
    def test_returns_expected_structure(self) -> None:
        model = tiny_model()
        optimizer = build_optimizer(model, TRAIN_CFG)
        stats = train_one_epoch(
            model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
            torch.device("cpu"), amp_dtype=None,
        )
        assert set(stats) == {"loss", "acc", "n"}
        assert stats["n"] == 16
        assert 0.0 <= stats["acc"] <= 100.0
        assert stats["loss"] > 0.0

    def test_parameters_are_updated(self) -> None:
        model = tiny_model()
        before = model[0].weight.detach().clone()
        optimizer = build_optimizer(model, TRAIN_CFG)
        train_one_epoch(
            model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
            torch.device("cpu"), amp_dtype=None,
        )
        assert not torch.equal(before, model[0].weight.detach()), "参数没有被更新"

    def test_model_left_in_train_mode(self) -> None:
        model = tiny_model()
        optimizer = build_optimizer(model, TRAIN_CFG)
        train_one_epoch(
            model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
            torch.device("cpu"), amp_dtype=None,
        )
        assert model.training is True


class TestEvaluate:
    def test_does_not_update_parameters(self) -> None:
        model = tiny_model()
        before = [p.detach().clone() for p in model.parameters()]
        stats = evaluate(
            model, tiny_loader(), build_criterion(TRAIN_CFG),
            torch.device("cpu"), amp_dtype=None,
        )
        after = [p.detach() for p in model.parameters()]
        for b, a in zip(before, after):
            assert torch.equal(b, a), "评估阶段修改了参数"
        assert stats["n"] == 16

    def test_switches_to_eval_mode(self) -> None:
        model = tiny_model()
        model.train()
        evaluate(model, tiny_loader(), build_criterion(TRAIN_CFG),
                 torch.device("cpu"), amp_dtype=None)
        assert model.training is False, "评估后模型仍处于 train 模式"

    def test_batch_norm_running_stats_frozen(self) -> None:
        """eval 模式下 BN 的 running_mean 不应被更新。"""
        model = tiny_model()
        model.train()
        train_one_epoch(model, tiny_loader(), build_criterion(TRAIN_CFG),
                        build_optimizer(model, TRAIN_CFG), torch.device("cpu"), None)
        before = model[1].running_mean.detach().clone()
        evaluate(model, tiny_loader(), build_criterion(TRAIN_CFG),
                 torch.device("cpu"), amp_dtype=None)
        assert torch.equal(before, model[1].running_mean)


# ---------------------------------------------------------------------------
# 命令行覆盖
# ---------------------------------------------------------------------------
class TestApplyOverrides:
    def base_cfg(self) -> dict:
        return {
            "experiment": {"seed": 0},
            "data": {"num_workers": 4},
            "model": {"name": "resnet18-cifar"},
            "train": {"epochs": 200, "batch_size": 128, "lr": 0.1},
            "augmentation": {"name": "c2_basic"},
            "eval": {},
        }

    def parse(self, argv: list[str]):
        return build_parser().parse_args(["--config", "configs/c2_basic.yaml", *argv])

    def test_seed_override(self) -> None:
        cfg = _apply_overrides(self.base_cfg(), self.parse(["--seed", "7"]))
        assert cfg["experiment"]["seed"] == 7

    def test_max_epochs_override(self) -> None:
        cfg = _apply_overrides(self.base_cfg(), self.parse(["--max-epochs", "5"]))
        assert cfg["train"]["epochs"] == 5

    def test_smoke_sets_tiny_settings(self) -> None:
        cfg = _apply_overrides(self.base_cfg(), self.parse(["--smoke"]))
        assert cfg["train"]["epochs"] == 2
        assert cfg["train"]["batch_size"] <= 64
        assert cfg["debug"]["limit_train"] == 512

    def test_smoke_keeps_multiprocessing_enabled(self) -> None:
        """smoke test 必须覆盖真实的 DataLoader 多进程路径。

        回归测试：最初 smoke 把 num_workers 设成 0，结果漏掉了 Windows
        spawn 下"worker_init_fn 不可 pickle"的致命错误，直到正式训练才暴露。
        """
        cfg = _apply_overrides(self.base_cfg(), self.parse(["--smoke"]))
        assert cfg["data"]["num_workers"] >= 1

    def test_learning_rate_is_not_overridable_by_cli(self) -> None:
        """lr 只能来自配置文件，这样每份配置都能被指纹化与审查。

        解析器里根本没有 --lr 参数，所以下面的调用应当直接报错。
        """
        with pytest.raises(SystemExit):
            self.parse(["--lr", "0.01"])

    def test_input_config_not_mutated(self) -> None:
        cfg = self.base_cfg()
        _apply_overrides(cfg, self.parse(["--seed", "9"]))
        assert cfg["experiment"]["seed"] == 0, "输入配置被就地修改了"


class TestTrainWithMixup:
    """C3 与 C2 的唯一差别就是"batch 进网络前是否混合"。

    因此测试要确认：开启 MixUp 之后，训练仍然正常（参数更新、指标在合理范围），
    并且默认路径（mixup_alpha=None）完全不受影响。
    """

    def test_runs_and_updates_parameters(self) -> None:
        model = tiny_model()
        before = model[0].weight.detach().clone()
        optimizer = build_optimizer(model, TRAIN_CFG)
        stats = train_one_epoch(
            model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
            torch.device("cpu"), amp_dtype=None, mixup_alpha=1.0,
        )
        assert set(stats) == {"loss", "acc", "n"}
        assert 0.0 <= stats["acc"] <= 100.0
        assert stats["loss"] > 0.0
        assert not torch.equal(before, model[0].weight.detach()), "参数没有被更新"

    def test_accuracy_differs_from_plain_training_definition(self) -> None:
        """MixUp 下的 acc 是 lam 加权口径，不是普通准确率。

        这里不比较数值大小（那取决于随机混合），只确认它仍在合法区间，
        并且与不开启 MixUp 时的口径互不污染。
        """
        model = tiny_model()
        optimizer = build_optimizer(model, TRAIN_CFG)
        stats = train_one_epoch(
            model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
            torch.device("cpu"), amp_dtype=None, mixup_alpha=0.2,
        )
        assert 0.0 <= stats["acc"] <= 100.0

    def test_mixup_path_is_reproducible_under_seed(self) -> None:
        import numpy as np

        def run_once() -> float:
            torch.manual_seed(7)
            np.random.seed(7)
            model = tiny_model()
            optimizer = build_optimizer(model, TRAIN_CFG)
            stats = train_one_epoch(
                model, tiny_loader(), build_criterion(TRAIN_CFG), optimizer,
                torch.device("cpu"), amp_dtype=None, mixup_alpha=1.0,
            )
            return stats["loss"]

        assert run_once() == pytest.approx(run_once(), rel=1e-9)


class TestEvaluateCollect:
    def test_collect_returns_confidences_and_correctness(self) -> None:
        model = tiny_model()
        stats = evaluate(
            model, tiny_loader(), build_criterion(TRAIN_CFG),
            torch.device("cpu"), amp_dtype=None, collect=True,
        )
        conf = stats["confidences"]
        corr = stats["correct"]
        assert conf.shape == (16,)
        assert corr.shape == (16,)
        assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0

    def test_confidence_matches_accuracy(self) -> None:
        """collect 与否的准确率必须一致（只是多收集了逐样本信息）。"""
        model = tiny_model()
        plain = evaluate(model, tiny_loader(), build_criterion(TRAIN_CFG),
                         torch.device("cpu"), amp_dtype=None)
        collected = evaluate(model, tiny_loader(), build_criterion(TRAIN_CFG),
                             torch.device("cpu"), amp_dtype=None, collect=True)
        assert plain["acc"] == pytest.approx(collected["acc"])
        # correct 的均值应等于准确率
        assert float(collected["correct"].mean()) * 100.0 == pytest.approx(collected["acc"])

    def test_no_collection_by_default(self) -> None:
        model = tiny_model()
        stats = evaluate(model, tiny_loader(), build_criterion(TRAIN_CFG),
                         torch.device("cpu"), amp_dtype=None)
        assert "confidences" not in stats


# ---------------------------------------------------------------------------
# DataLoader worker：必须能被 pickle 跨进程传过去
# ---------------------------------------------------------------------------
class TestWorkerInitFn:
    def test_is_module_level_and_picklable(self) -> None:
        """回归测试：worker_init_fn 不能是闭包。

        Windows 上用 spawn 启动 DataLoader worker，父进程要把
        worker_init_fn **pickle** 之后传给子进程。若它定义在函数内部，
        pickle 会失败并报：
            AttributeError: Can't get local object '...<locals>._worker_init'
        这条测试 1 毫秒内就能抓住那类错误，不必等一次真实训练。
        """
        import pickle

        from src.train import worker_init_fn

        restored = pickle.loads(pickle.dumps(worker_init_fn))
        assert restored is worker_init_fn

    def test_sets_numpy_seed_deterministically(self) -> None:
        import numpy as np

        from src.train import worker_init_fn

        torch.manual_seed(123)
        worker_init_fn(0)
        first = np.random.rand(3)

        torch.manual_seed(123)
        worker_init_fn(0)
        second = np.random.rand(3)

        assert np.array_equal(first, second)

    def test_different_worker_ids_differ(self) -> None:
        import numpy as np

        from src.train import worker_init_fn

        torch.manual_seed(123)
        worker_init_fn(0)
        a = np.random.rand(3)
        torch.manual_seed(123)
        worker_init_fn(1)
        b = np.random.rand(3)

        assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# run 目录：不覆盖
# ---------------------------------------------------------------------------
class TestCreateRunDir:
    def test_creates_directory(self, tmp_path: Path) -> None:
        run_dir = create_run_dir(tmp_path, "c2_basic-s0-20260101-000000")
        assert run_dir.is_dir()

    def test_refuses_to_overwrite(self, tmp_path: Path) -> None:
        run_id = "c2_basic-s0-20260101-000000"
        create_run_dir(tmp_path, run_id)
        with pytest.raises(FileExistsError, match="拒绝覆盖"):
            create_run_dir(tmp_path, run_id)

    def test_existing_file_with_same_name_also_blocks(self, tmp_path: Path) -> None:
        run_id = "collision"
        (tmp_path / run_id).write_text("x", encoding="utf-8")
        with pytest.raises(FileExistsError):
            create_run_dir(tmp_path, run_id)
