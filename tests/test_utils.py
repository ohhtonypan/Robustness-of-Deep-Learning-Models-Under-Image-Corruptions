"""tests/test_utils.py —— 种子、环境指纹与结果落盘的单元测试

为什么这些"工具函数"也要测
--------------------------
它们不是可有可无的胶水代码，而是复现性的载体：

    * 若 `seed_everything` 实际没生效，所有"多种子"结论都失去意义；
    * 若 `git_commit` 返回 "unknown"，报告里的数字就无法追溯到代码版本
      （本项目开发过程中就真实出现过这个 bug：参数列表写错导致
      `git rev-parse --short` 没有拿到 revision）；
    * 若 `append_csv_row` 覆盖而不是追加，夜间批次中途崩溃就会丢失已完成的结果。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.utils import (
    append_csv_row,
    environment_info,
    git_commit,
    make_run_id,
    make_rng,
    save_json,
    seed_everything,
    setup_logger,
)


# ---------------------------------------------------------------------------
# 随机种子
# ---------------------------------------------------------------------------
class TestSeedEverything:
    def test_numpy_reproducible(self) -> None:
        seed_everything(7)
        a = np.random.rand(5)
        seed_everything(7)
        b = np.random.rand(5)
        assert np.array_equal(a, b)

    def test_torch_reproducible(self) -> None:
        torch = pytest.importorskip("torch")
        seed_everything(7)
        a = torch.rand(5)
        seed_everything(7)
        b = torch.rand(5)
        assert torch.equal(a, b)

    def test_python_random_reproducible(self) -> None:
        import random

        seed_everything(7)
        a = [random.random() for _ in range(3)]
        seed_everything(7)
        b = [random.random() for _ in range(3)]
        assert a == b

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="非负"):
            seed_everything(-1)


class TestMakeRng:
    def test_same_seed_and_stream_reproducible(self) -> None:
        a = make_rng(0, "mixup").random(4)
        b = make_rng(0, "mixup").random(4)
        assert np.array_equal(a, b)

    def test_different_streams_differ(self) -> None:
        """不同用途必须得到不同的随机序列。

        这是把"数据顺序"与"增强随机性"解耦的技术前提：
        否则改 batch 数就会连带改变增强序列，让消融实验同时改了两个因素。
        """
        a = make_rng(0, "mixup").random(4)
        b = make_rng(0, "augmix").random(4)
        assert not np.array_equal(a, b)

    def test_different_seeds_differ(self) -> None:
        a = make_rng(0, "mixup").random(4)
        b = make_rng(1, "mixup").random(4)
        assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# 环境指纹
# ---------------------------------------------------------------------------
class TestEnvironmentInfo:
    def test_has_core_keys(self) -> None:
        info = environment_info()
        for key in ("timestamp", "python", "platform", "cpu_count", "git_commit"):
            assert key in info
        assert info["python"].startswith("3.")

    def test_reports_torch_and_cuda_state(self) -> None:
        info = environment_info()
        assert "torch" in info
        assert "cuda_available" in info
        # 本项目要求 GPU 可用；若这里失败，说明环境退化到 CPU（见 B1）
        assert info.get("cuda_available") is True, (
            f"CUDA 不可用：torch={info.get('torch')}。"
            "请检查是否被 CPU 版 torch 覆盖。"
        )

    def test_json_serializable(self) -> None:
        """env.txt 要写成 JSON，必须能序列化（不能含 Path / ndarray 等对象）。"""
        json.dumps(environment_info())


class TestGitCommit:
    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[1] / ".git").is_dir(),
        reason="不在 git 仓库中（例如从压缩包解压的副本）",
    )
    def test_returns_real_hash(self) -> None:
        """回归测试：曾因参数列表写错导致永远返回 "unknown"。"""
        value = git_commit()
        assert value != "unknown", "git_commit 未能读取 commit hash"
        assert re.fullmatch(r"[0-9a-f]{7,40}(-dirty)?", value), f"格式异常: {value}"


# ---------------------------------------------------------------------------
# 结果落盘
# ---------------------------------------------------------------------------
class TestSaveJson:
    def test_writes_utf8_and_reads_back(self, tmp_path: Path) -> None:
        payload = {"条件": "c1_none", "mca": 88.5}
        out = save_json(payload, tmp_path / "sub" / "metrics.json")
        assert out.is_file()
        assert json.loads(out.read_text(encoding="utf-8")) == payload

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        save_json({"a": 1}, tmp_path / "x" / "y" / "z.json")
        assert (tmp_path / "x" / "y" / "z.json").is_file()


class TestAppendCsvRow:
    def test_writes_header_once(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        append_csv_row(path, {"run": "a", "mca": 1.0})
        append_csv_row(path, {"run": "b", "mca": 2.0})
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == "run,mca"
        assert len(lines) == 3

    def test_appends_not_overwrites(self, tmp_path: Path) -> None:
        """夜间批次中途崩溃时，已完成的结果不能丢。"""
        path = tmp_path / "results.csv"
        for i in range(5):
            append_csv_row(path, {"run": f"r{i}"})
        assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 6


class TestRunId:
    def test_format(self) -> None:
        run_id = make_run_id("c4_augmix", 2)
        assert run_id.startswith("c4_augmix-s2-")
        assert re.search(r"\d{8}-\d{6}$", run_id)

    def test_unique_across_time_or_seed(self) -> None:
        assert make_run_id("c1_none", 0) != make_run_id("c1_none", 1)


class TestLogger:
    def test_writes_utf8_file_without_duplicate_lines(self, tmp_path: Path) -> None:
        """显式 UTF-8 的 FileHandler：避免依赖 shell 重定向的编码（ENV §9.4）。

        同时验证幂等性：重复调用不会累积 handler 导致每行日志写两遍。
        """
        log_path = tmp_path / "train.log"
        logger = setup_logger("test_logger", log_path)
        logger = setup_logger("test_logger", log_path)  # 重复调用
        logger.info("中文日志 %s", "ok")

        content = log_path.read_text(encoding="utf-8")
        assert content.count("中文日志 ok") == 1, "日志被写入了多次"

    def test_no_file_handler_when_path_is_none(self) -> None:
        logger = setup_logger("test_logger_no_file")
        assert all(
            not isinstance(h, __import__("logging").FileHandler)
            for h in logger.handlers
        )
