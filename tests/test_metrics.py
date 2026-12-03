"""tests/test_metrics.py —— 指标的单元测试

测试原则
--------
1. **用手算就能验证的例子**：不引入随机性，这样测试失败时能立刻指出错在哪。
2. **测试边界而不是只测典型值**：0% 和 100% 准确率、单一条件、形状不符。
3. **测试"会不会悄悄给出错误答案"**：例如把百分数（0~100）误传成准确率（0~1）
   时，函数应当报错而不是算出一个看似合理的数。
"""

from __future__ import annotations

import numpy as np
import pytest

from src import metrics


# ---------------------------------------------------------------------------
# as_cell_matrix：输入校验
# ---------------------------------------------------------------------------
class TestAsCellMatrix:
    def test_accepts_nested_list(self) -> None:
        arr = metrics.as_cell_matrix([[1.0, 0.5], [0.0, 0.25]])
        assert arr.shape == (2, 2)
        assert arr.dtype == np.float64

    def test_rejects_1d(self) -> None:
        with pytest.raises(ValueError, match="二维"):
            metrics.as_cell_matrix([0.5, 0.6, 0.7])

    def test_rejects_nan(self) -> None:
        with pytest.raises(ValueError, match="NaN"):
            metrics.as_cell_matrix([[0.5, np.nan]])

    def test_rejects_percentage_scale(self) -> None:
        """把 95.0（百分数）当成 0.95 传进来是最常见的手误，必须报错。"""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            metrics.as_cell_matrix([[95.0, 94.0]])

    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            metrics.as_cell_matrix([[-0.1, 0.5]])


# ---------------------------------------------------------------------------
# Wilson 置信区间
# ---------------------------------------------------------------------------
class TestWilsonInterval:
    def test_known_value(self) -> None:
        """9500/10000 = 95% 的 Wilson 下界应约为 0.9456。"""
        lo, hi = metrics.wilson_interval(9500, 10000)
        assert lo == pytest.approx(0.9456, abs=1e-3)
        assert hi == pytest.approx(0.9544, abs=1e-3)

    def test_bounds_never_exceed_unit_interval(self) -> None:
        """准确率为 0 或 1 时，朴素 Wald 区间会越界到 [0,1] 之外；Wilson 不会。"""
        for successes in (0, 1, 9999, 10000):
            lo, hi = metrics.wilson_interval(successes, 10000)
            assert 0.0 <= lo <= hi <= 1.0

    def test_interval_contains_point_estimate(self) -> None:
        lo, hi = metrics.wilson_interval(1234, 5000)
        assert lo <= 1234 / 5000 <= hi

    def test_wider_when_sample_smaller(self) -> None:
        narrow = metrics.wilson_interval(950, 1000)
        wide = metrics.wilson_interval(95, 100)
        assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])

    def test_rejects_invalid_counts(self) -> None:
        with pytest.raises(ValueError):
            metrics.wilson_interval(10, 0)
        with pytest.raises(ValueError):
            metrics.wilson_interval(11, 10)


# ---------------------------------------------------------------------------
# 主指标
# ---------------------------------------------------------------------------
class TestPrimaryMetrics:
    def test_mca_hand_computed(self) -> None:
        # (1.0 + 0.0 + 0.5 + 0.5) / 4 = 0.5 -> 50%
        assert metrics.mean_corruption_accuracy([[1.0, 0.0], [0.5, 0.5]]) == pytest.approx(50.0)

    def test_mce_is_complement_of_mca(self) -> None:
        cell = [[0.9, 0.8], [0.7, 0.6]]
        assert metrics.mean_corruption_error(cell) == pytest.approx(
            100.0 - metrics.mean_corruption_accuracy(cell)
        )

    def test_mca_full_accuracy(self) -> None:
        assert metrics.mean_corruption_accuracy(np.ones((19, 5))) == pytest.approx(100.0)

    def test_mca_zero_accuracy(self) -> None:
        assert metrics.mean_corruption_error(np.zeros((19, 5))) == pytest.approx(100.0)

    def test_per_corruption_error_shape_and_values(self) -> None:
        cell = np.array([[1.0, 1.0], [0.0, 0.5]])  # 2 腐蚀 x 2 severity
        err = metrics.per_corruption_error(cell)
        assert err.shape == (2,)
        # 第 0 行：两个 severity 都全对 -> 误差 0 pp
        assert err[0] == pytest.approx(0.0)
        # 第 1 行：准确率 0.0 与 0.5，平均 0.25 -> 误差 75 pp
        assert err[1] == pytest.approx(75.0)

    def test_severity_curve_values(self) -> None:
        cell = np.array([[1.0, 0.5], [0.0, 0.5]])
        curve = metrics.severity_curve(cell)
        # severity 0 列平均 (1.0+0.0)/2 = 0.5 -> 50%
        # severity 1 列平均 (0.5+0.5)/2 = 0.5 -> 50%
        assert curve.tolist() == pytest.approx([50.0, 50.0])


class TestRelativeCorruptionError:
    def test_identical_models_give_one(self) -> None:
        cell = np.array([[0.9, 0.8], [0.7, 0.6]])
        value, vector = metrics.relative_corruption_error(cell, cell)
        assert value == pytest.approx(1.0)
        assert vector.tolist() == pytest.approx([1.0, 1.0])

    def test_better_than_reference_is_below_one(self) -> None:
        """误差更小 => 比值 < 1 => 说明比参考模型更好。"""
        model = np.array([[0.95, 0.95]])
        reference = np.array([[0.50, 0.50]])
        value, _ = metrics.relative_corruption_error(model, reference)
        assert value == pytest.approx(0.1)  # 5% 误差 / 50% 误差

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="形状不一致"):
            metrics.relative_corruption_error(np.ones((2, 5)), np.ones((3, 5)))

    def test_handles_zero_reference_error(self) -> None:
        """参考模型在某腐蚀上完全正确时不能除零。"""
        model = np.array([[0.9, 0.9]])
        reference = np.array([[1.0, 1.0]])
        value, _ = metrics.relative_corruption_error(model, reference)
        assert np.isfinite(value)
        assert value > 0.0


# ---------------------------------------------------------------------------
# bootstrap 置信区间
# ---------------------------------------------------------------------------
class TestBootstrap:
    def test_interval_contains_sample_mean(self) -> None:
        values = np.linspace(0.5, 0.9, 95)
        lo, hi = metrics.bootstrap_mean_ci(values, n_boot=500, seed=0)
        assert lo <= values.mean() <= hi

    def test_reproducible_for_same_seed(self) -> None:
        values = np.random.default_rng(1).random(200)
        a = metrics.bootstrap_mean_ci(values, n_boot=300, seed=42)
        b = metrics.bootstrap_mean_ci(values, n_boot=300, seed=42)
        assert a == b

    def test_different_seed_changes_result(self) -> None:
        values = np.random.default_rng(1).random(200)
        a = metrics.bootstrap_mean_ci(values, n_boot=300, seed=1)
        b = metrics.bootstrap_mean_ci(values, n_boot=300, seed=2)
        assert a != b

    def test_constant_input_gives_degenerate_interval(self) -> None:
        lo, hi = metrics.bootstrap_mean_ci(np.full(50, 0.7), n_boot=100, seed=0)
        assert lo == pytest.approx(0.7) and hi == pytest.approx(0.7)

    def test_rejects_empty_and_bad_alpha(self) -> None:
        with pytest.raises(ValueError):
            metrics.bootstrap_mean_ci([])
        with pytest.raises(ValueError):
            metrics.bootstrap_mean_ci([1.0, 2.0], alpha=0.0)


# ---------------------------------------------------------------------------
# 校准指标（ECE / MCE）
# ---------------------------------------------------------------------------
class TestCalibration:
    def test_perfectly_calibrated_gives_zero(self) -> None:
        """置信度 0.8 的样本里恰好 80% 正确 -> ECE ≈ 0。"""
        confidences = [0.8] * 100
        correct = [1] * 80 + [0] * 20
        assert metrics.expected_calibration_error(confidences, correct) == pytest.approx(0.0, abs=1e-9)

    def test_hand_computed_overconfidence(self) -> None:
        """置信度 0.9、实际准确率 0.75 -> ECE = |0.75 - 0.9| = 0.15。"""
        assert metrics.expected_calibration_error([0.9] * 4, [1, 1, 1, 0]) == pytest.approx(0.15)

    def test_hand_computed_underconfidence(self) -> None:
        """置信度 0.6、实际准确率 1.0 -> ECE = 0.4。"""
        assert metrics.expected_calibration_error([0.6] * 5, [1] * 5) == pytest.approx(0.4)

    def test_bounded_in_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        conf = rng.random(500)
        correct = rng.random(500) < conf
        ece = metrics.expected_calibration_error(conf, correct)
        assert 0.0 <= ece <= 1.0

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="不能为空"):
            metrics.expected_calibration_error([], [])

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="长度不一致"):
            metrics.expected_calibration_error([0.5, 0.6], [1])

    def test_out_of_range_confidence_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\[0,1\]"):
            metrics.expected_calibration_error([1.5], [1])

    def test_bad_n_bins_raises(self) -> None:
        with pytest.raises(ValueError, match="n_bins"):
            metrics.expected_calibration_error([0.5], [1], n_bins=0)

    def test_reliability_table_covers_all_samples(self) -> None:
        confidences = np.linspace(0.05, 0.95, 100)
        correct = np.ones(100, dtype=bool)
        rows = metrics.reliability_table(confidences, correct, n_bins=10)
        assert sum(r["count"] for r in rows) == 100
        # 每个非空箱的统计量应自洽
        for row in rows:
            assert row["bin_lower"] <= row["mean_confidence"] <= row["bin_upper"] + 1e-9

    def test_mce_is_at_least_ece(self) -> None:
        """MCE 是"最差那一箱"，而 ECE 是加权平均，所以 MCE >= ECE。"""
        conf = np.array([0.95] * 50 + [0.55] * 50)
        correct = np.array([1] * 25 + [0] * 25 + [1] * 40 + [0] * 10, dtype=bool)
        ece = metrics.expected_calibration_error(conf, correct)
        mce = metrics.maximum_calibration_error(conf, correct)
        assert mce >= ece - 1e-9


# ---------------------------------------------------------------------------
# 汇总函数（写进 metrics.json 的结构）
# ---------------------------------------------------------------------------
class TestSummarize:
    def test_returns_expected_keys(self) -> None:
        cell = np.full((19, 5), 0.8)
        out = metrics.summarize_corruption_results(cell)
        for key in (
            "n_corruptions", "n_severities", "mca", "mce_raw",
            "per_corruption_error", "severity_accuracy", "mca_bootstrap_ci95",
        ):
            assert key in out, f"缺少键 {key}"
        assert out["n_corruptions"] == 19
        assert out["n_severities"] == 5
        assert len(out["per_corruption_error"]) == 19
        assert len(out["severity_accuracy"]) == 5

    def test_with_reference_adds_rce(self) -> None:
        cell = np.full((19, 5), 0.8)
        out = metrics.summarize_corruption_results(cell, reference_cell_accuracy=cell)
        assert out["rce"] == pytest.approx(1.0)

    def test_without_reference_has_no_rce(self) -> None:
        out = metrics.summarize_corruption_results(np.full((19, 5), 0.8))
        assert "rce" not in out

    def test_corruption_names_length_checked(self) -> None:
        with pytest.raises(ValueError, match="长度"):
            metrics.summarize_corruption_results(
                np.full((19, 5), 0.8), corruption_names=["only_one"]
            )
