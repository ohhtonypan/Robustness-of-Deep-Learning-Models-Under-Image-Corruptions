"""tests/test_config.py —— 配置系统的单元测试

配置系统是本项目"公平比较"的技术基础（协议 §7）：
四个条件共享的超参必须在物理上只有一份（base.yaml），
否则改了一个共享超参却漏掉某个条件，就会产生不易察觉的不公平。

因此这里重点测试三件事：
    1. `extends` 继承链是否真的把父配置合并进来了；
    2. 覆盖是否只影响目标键，不污染其他键；
    3. 配置写错时（缺键、循环继承、文件不存在）是否**立刻报错**。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import (
    REQUIRED_TOP_LEVEL,
    ConfigError,
    config_fingerprint,
    deep_merge,
    describe,
    load_config,
    resolve_paths,
    save_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
CONDITIONS = ("c1_none", "c2_basic", "c3_mixup", "c4_augmix")


# ---------------------------------------------------------------------------
# deep_merge
# ---------------------------------------------------------------------------
class TestDeepMerge:
    def test_nested_merge_is_per_key(self) -> None:
        base = {"train": {"epochs": 200, "lr": 0.1}, "model": {"name": "a"}}
        override = {"train": {"lr": 0.05}}
        merged = deep_merge(base, override)
        assert merged["train"]["epochs"] == 200   # 未被覆盖
        assert merged["train"]["lr"] == 0.05      # 被覆盖
        assert merged["model"]["name"] == "a"

    def test_does_not_mutate_inputs(self) -> None:
        base = {"a": {"b": 1}}
        override = {"a": {"c": 2}}
        deep_merge(base, override)
        assert base == {"a": {"b": 1}}, "base 被修改了"
        assert override == {"a": {"c": 2}}, "override 被修改了"

    def test_new_keys_added(self) -> None:
        merged = deep_merge({"a": 1}, {"b": 2})
        assert merged == {"a": 1, "b": 2}

    def test_scalar_replaces_dict(self) -> None:
        merged = deep_merge({"a": {"b": 1}}, {"a": None})
        assert merged["a"] is None


# ---------------------------------------------------------------------------
# 真实配置文件
# ---------------------------------------------------------------------------
class TestRealConfigs:
    @pytest.mark.parametrize("condition", CONDITIONS)
    def test_loads_and_has_required_keys(self, condition: str) -> None:
        cfg = load_config(CONFIG_DIR / f"{condition}.yaml")
        for key in REQUIRED_TOP_LEVEL:
            assert key in cfg, f"{condition} 缺少顶层键 {key}"

    @pytest.mark.parametrize("condition", CONDITIONS)
    def test_augmentation_name_matches_filename(self, condition: str) -> None:
        cfg = load_config(CONFIG_DIR / f"{condition}.yaml")
        assert cfg["augmentation"]["name"] == condition
        assert cfg["experiment"]["name"] == condition

    def test_inherits_shared_hyperparameters_from_base(self) -> None:
        """四个条件必须从 base 继承到完全相同的训练超参。

        这是公平性的第一道防线：如果某条件自己写了 epochs，测试会失败。
        """
        base = load_config(CONFIG_DIR / "base.yaml")
        for condition in CONDITIONS:
            cfg = load_config(CONFIG_DIR / f"{condition}.yaml")
            for key in ("epochs", "batch_size", "lr", "weight_decay", "epochs"):
                assert cfg["train"][key] == base["train"][key], (
                    f"{condition} 的 train.{key} 与 base 不一致："
                    f"{cfg['train'][key]} vs {base['train'][key]}"
                )

    def test_same_data_split_across_conditions(self) -> None:
        splits = {
            (load_config(CONFIG_DIR / f"{c}.yaml")["data"]["val_size"],
             load_config(CONFIG_DIR / f"{c}.yaml")["data"]["total_train"])
            for c in CONDITIONS
        }
        assert len(splits) == 1, f"四个条件的数据划分不一致: {splits}"

    def test_fingerprints_are_distinct(self) -> None:
        fps = {c: config_fingerprint(load_config(CONFIG_DIR / f"{c}.yaml")) for c in CONDITIONS}
        assert len(set(fps.values())) == len(CONDITIONS), f"指纹重复: {fps}"

    def test_c3_documents_alpha_source(self) -> None:
        """C3 的 mixup alpha 必须有可追溯来源（待核实项 P6 已从官方代码解决）。

        之前这里是断言 `_status` 以 PENDING 开头；核实后改为断言
        alpha 取值与来源出处都已写死在配置里。
        """
        cfg = load_config(CONFIG_DIR / "c3_mixup.yaml")
        mixup = cfg["augmentation"]["mixup"]
        assert mixup["alpha"] == pytest.approx(1.0)
        assert "mixup-cifar10" in mixup["source"], "来源必须指向官方参考实现"
        assert "_status" not in mixup, "已核实，不应再保留 PENDING 标记"

    def test_c4_parameters_are_explicitly_null(self) -> None:
        """C4 的 AugMix 超参在从官方仓库抄录前必须是 null。

        若被填成猜测值，测试失败——这是有意设置的一道闸门
        （见 docs/experimental_protocol.md 附录 A · P7）。
        """
        cfg = load_config(CONFIG_DIR / "c4_augmix.yaml")
        augmix = cfg["augmentation"]["augmix"]
        for key in ("k", "depth", "alpha", "severity", "jsd_weight"):
            assert augmix[key] is None, f"augmix.{key} 应保持 null，直到从官方代码抄录"


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------
class TestConfigErrors:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="不存在"):
            load_config(tmp_path / "nope.yaml")

    def test_missing_required_key(self, tmp_path: Path) -> None:
        path = tmp_path / "partial.yaml"
        path.write_text(yaml.safe_dump({"experiment": {"name": "x"}}), encoding="utf-8")
        with pytest.raises(ConfigError, match="缺少必需的顶层键"):
            load_config(path)

    def test_circular_extends(self, tmp_path: Path) -> None:
        (tmp_path / "a.yaml").write_text("extends: b.yaml\nexperiment: {}\n", encoding="utf-8")
        (tmp_path / "b.yaml").write_text("extends: a.yaml\nexperiment: {}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="循环继承"):
            load_config(tmp_path / "a.yaml")

    def test_non_mapping_toplevel(self, tmp_path: Path) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="映射"):
            load_config(path)

    def test_empty_file_reports_missing_keys(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ConfigError, match="缺少必需的顶层键"):
            load_config(path)

    def test_extends_key_not_left_in_result(self) -> None:
        cfg = load_config(CONFIG_DIR / "c1_none.yaml")
        assert "extends" not in cfg


# ---------------------------------------------------------------------------
# 指纹与路径
# ---------------------------------------------------------------------------
class TestFingerprint:
    def test_stable_across_calls(self) -> None:
        cfg = load_config(CONFIG_DIR / "c2_basic.yaml")
        assert config_fingerprint(cfg) == config_fingerprint(cfg)

    def test_changes_when_value_changes(self) -> None:
        cfg = load_config(CONFIG_DIR / "c2_basic.yaml")
        before = config_fingerprint(cfg)
        cfg["train"]["lr"] = 0.01
        assert config_fingerprint(cfg) != before

    def test_insensitive_to_key_order(self) -> None:
        a = {"x": 1, "y": {"p": 2, "q": 3}}
        b = {"y": {"q": 3, "p": 2}, "x": 1}
        assert config_fingerprint(a) == config_fingerprint(b)


class TestResolvePaths:
    def test_makes_paths_absolute_without_mutating(self) -> None:
        cfg = load_config(CONFIG_DIR / "c1_none.yaml")
        original = cfg["data"]["root"]
        resolved = resolve_paths(cfg, REPO_ROOT)
        assert cfg["data"]["root"] == original, "输入配置被修改了"
        assert Path(resolved["data"]["root"]).is_absolute()
        assert Path(resolved["experiment"]["output_dir"]).is_absolute()

    def test_absent_optional_key_is_fine(self) -> None:
        cfg = load_config(CONFIG_DIR / "c1_none.yaml")
        cfg["eval"].pop("figures_dir", None)
        resolve_paths(cfg, REPO_ROOT)  # 不应抛错


class TestSaveRoundTrip:
    def test_save_and_reload_preserves_values(self, tmp_path: Path) -> None:
        cfg = load_config(CONFIG_DIR / "c4_augmix.yaml")
        out = tmp_path / "saved.yaml"
        save_config(cfg, out)
        reloaded = load_config(out)
        assert config_fingerprint(cfg) == config_fingerprint(reloaded)


class TestDescribe:
    def test_contains_key_fields(self) -> None:
        cfg = load_config(CONFIG_DIR / "c3_mixup.yaml")
        text = describe(cfg)
        assert "c3_mixup" in text
        assert "fingerprint" in text
        assert "200" in text
