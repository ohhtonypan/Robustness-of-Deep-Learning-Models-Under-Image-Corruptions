"""src/metrics.py —— 腐蚀鲁棒性的评价指标

本模块只做**纯数值计算**：输入数组，输出数字或数组。
它不读文件、不碰 GPU、不导入 torch —— 因此可以被任何人独立验证。

指标定义（与 docs/experimental_protocol.md §8 严格一致）
--------------------------------------------------------
记号：$m$ 模型，$c\\in[1,19]$ 腐蚀类型，$s\\in[1,5]$ severity，$N=10{,}000$。

1. **单条件准确率**
   $$a_{c,s}=\\frac{1}{N}\\sum_{i=1}^{N}\\mathbb{1}[\\hat y_i = y_i]$$

2. **MCA（Mean Corruption Accuracy）** —— 主指标之一
   $$\\mathrm{MCA}=\\frac{1}{95}\\sum_{c,s} a_{c,s}\\times 100\\ (\\%)$$
   含义：把所有 95 个 (腐蚀, 强度) 条件一视同仁地平均后，模型的准确率。

3. **mCE_raw（未归一化的平均腐蚀误差）** —— 主指标之二
   $$\\mathrm{mCE_{raw}}=100-\\mathrm{MCA}\\quad(\\text{百分点})$$
   注意：它**不是**文献里的 mCE。文献的 mCE 会除以一个参考模型的误差，
   而那个参考误差向量我们拿不到（待核实项 P1）。所以本项目的
   mCE_raw 定义无歧义，但**不能与文献数值直接比较**。

4. **rCE（相对腐蚀误差）**
   $$\\mathrm{rCE}=\\frac{1}{19}\\sum_{c}\\frac{\\sum_s E_{c,s}}{\\sum_s E^{\\text{ref}}_{c,s}}$$
   其中 $E=100(1-a)$。分母是本项目自己的 C1 基线。
   **只在本项目内部有意义**，不可与文献比较。

为什么主指标不用标准 mCE
-------------------------
标准 mCE 依赖"参考模型的误差向量"。这个向量要么来自官方发布（本机不可得），
要么由我们自己训练一个参考模型得到（引入额外假设）。
把主结论建立在一个外部依赖上，会让"复现失败"无法区分是实现问题还是参考值问题。
因此主指标选择**定义无歧义、不依赖外部量**的 MCA / mCE_raw。
"""

from __future__ import annotations

from typing import Any

import numpy as np

# 类型别名：形状为 (n_corruptions, n_severities) 的准确率矩阵，取值 [0, 1]
CellMatrix = np.ndarray


# ---------------------------------------------------------------------------
# 0. 输入校验
# ---------------------------------------------------------------------------
def as_cell_matrix(cell_accuracy: Any, name: str = "cell_accuracy") -> CellMatrix:
    """把输入规整成二维浮点数组，并检查取值范围。

    参数
    ----
    cell_accuracy : 形状 (C, S) 的数组，或可被转换为此形状的嵌套列表。
        元素是**准确率**（0~1），不是准确率的百分数。
    name : 出错信息里使用的变量名。

    返回
    ----
    np.ndarray, dtype=float64。

    抛出
    ------
    ValueError
        输入不是二维、含 NaN、或取值超出 [0, 1]。

    >>> as_cell_matrix([[1.0, 0.5], [0.0, 0.25]]).shape
    (2, 2)
    """
    arr = np.asarray(cell_accuracy, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是二维 (腐蚀数, severity数)，当前 ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含 NaN 或 Inf")
    if arr.min() < -1e-12 or arr.max() > 1 + 1e-12:
        raise ValueError(
            f"{name} 的取值必须在 [0, 1]（是准确率，不是百分数）；"
            f"实际范围 [{arr.min():.4f}, {arr.max():.4f}]"
        )
    return arr


# ---------------------------------------------------------------------------
# 1. 二项比例的置信区间
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 得分区间，用于单个准确率的不确定度。

    为什么不用最朴素的 Wald 区间 $p \\pm z\\sqrt{p(1-p)/n}$：
        当 $p$ 接近 0 或 1 时（高准确率模型正是这种情况），
        Wald 区间会越界到 [0,1] 之外，且严重低估不确定性。
        Wilson 区间没有这个问题，且在 $n$ 较小时表现良好。

    参数
    ----
    successes : 正确样本数。
    total : 样本总数。
    z : 正态分位数；1.96 对应 95% 置信水平。

    返回
    ----
    (lower, upper)，均已裁剪到 [0, 1]。

    >>> round(wilson_interval(9500, 10000)[0], 3)
    0.946
    """
    if total <= 0:
        raise ValueError(f"total 必须为正，收到 {total}")
    if not 0 <= successes <= total:
        raise ValueError(f"successes={successes} 超出 [0, {total}]")

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denom

    return float(max(0.0, center - half)), float(min(1.0, center + half))


# ---------------------------------------------------------------------------
# 2. 主指标
# ---------------------------------------------------------------------------
def mean_corruption_accuracy(cell_accuracy: Any) -> float:
    """MCA：所有 (腐蚀, severity) 条件准确率的平均，单位为百分数。

    >>> mean_corruption_accuracy([[1.0, 0.0], [0.5, 0.5]])
    50.0
    """
    arr = as_cell_matrix(cell_accuracy)
    return float(arr.mean() * 100.0)


def mean_corruption_error(cell_accuracy: Any) -> float:
    """mCE_raw：平均腐蚀误差，单位为百分点，等于 100 - MCA。

    >>> mean_corruption_error([[1.0, 0.0], [0.5, 0.5]])
    50.0
    """
    return 100.0 - mean_corruption_accuracy(cell_accuracy)


def per_corruption_error(cell_accuracy: Any) -> np.ndarray:
    """按腐蚀类型聚合的误差（先对 severity 取平均），单位百分点。

    返回形状 (n_corruptions,)。用于画"逐腐蚀剖面"图（协议 Fig.3）。
    """
    arr = as_cell_matrix(cell_accuracy)
    return (1.0 - arr.mean(axis=1)) * 100.0


def severity_curve(cell_accuracy: Any) -> np.ndarray:
    """按 severity 聚合的准确率（先对腐蚀取平均），单位百分数。

    返回形状 (n_severities,)。用于画 severity 曲线（协议 Fig.2）。
    """
    arr = as_cell_matrix(cell_accuracy)
    return arr.mean(axis=0) * 100.0


def relative_corruption_error(
    cell_accuracy: Any,
    reference_cell_accuracy: Any,
    eps: float = 1e-8,
) -> tuple[float, np.ndarray]:
    """rCE：相对参考模型的腐蚀误差比值。

    参数
    ----
    cell_accuracy : 待评估模型的 (C, S) 准确率矩阵。
    reference_cell_accuracy : 参考模型的 (C, S) 准确率矩阵，形状必须一致。
    eps : 防止除零的小量。参考模型在某一腐蚀上误差恰为 0 时会发生。

    返回
    ----
    (标量 rCE, 逐腐蚀比值数组)

    说明
    ----
    数值 < 1 表示**比参考模型更好**，> 1 表示更差。
    **本指标只在本项目内部有意义**，不可与文献中的 mCE 比较。

    >>> rel, _ = relative_corruption_error([[1.0]], [[0.5]])
    >>> round(rel, 3)
    0.0
    """
    arr = as_cell_matrix(cell_accuracy)
    ref = as_cell_matrix(reference_cell_accuracy, "reference_cell_accuracy")
    if arr.shape != ref.shape:
        raise ValueError(f"形状不一致: {arr.shape} vs {ref.shape}")

    err = (1.0 - arr).sum(axis=1)
    ref_err = (1.0 - ref).sum(axis=1)
    ratios = err / np.maximum(ref_err, eps)
    return float(ratios.mean()), ratios


# ---------------------------------------------------------------------------
# 3. 校准指标（ECE）
# ---------------------------------------------------------------------------
def expected_calibration_error(
    confidences: Any,
    correct: Any,
    n_bins: int = 15,
) -> float:
    """期望校准误差（Expected Calibration Error, ECE）。

    含义
    ----
    "模型说 90% 有把握时，它真的对了 90% 吗？"

    计算方式
    --------
    把置信度 $\\hat{p}$ 与真实是否正确 $o \\in \\{0,1\\}$ 按置信度分箱：

    $$\\mathrm{ECE} = \\sum_{b=1}^{B} \\frac{|B_b|}{n}
        \\Big| \\mathrm{acc}(B_b) - \\mathrm{conf}(B_b) \\Big|$$

    其中 $\\mathrm{acc}(B_b)$ 是第 $b$ 箱里的实际准确率，
    $\\mathrm{conf}(B_b)$ 是该箱里置信度的平均值。

    参数
    ----
    confidences : 每个样本的预测置信度（最大 softmax 概率），取值 [0, 1]。
    correct : 每个样本是否分类正确（bool 或 0/1）。
    n_bins : 分箱数。15 是文献常用值（R21）。

    返回
    ----
    ECE，取值 [0, 1]。报告时通常乘以 100 变成百分数。

    局限（必须知道）
    ----------------
    ECE 是一个**分箱估计**，对 `n_bins` 敏感；且它把所有样本压成一个标量，
    可能掩盖"某些置信区间的校准很好、另一些很差"的情况。
    因此同时提供 `reliability_table` 供画可靠性图。

    >>> ece = expected_calibration_error([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0])
    >>> round(ece, 3)   # 置信度 0.9，实际准确率 0.75
    0.15
    """
    conf = np.asarray(confidences, dtype=np.float64).ravel()
    obs = np.asarray(correct).ravel().astype(np.float64)

    if conf.size == 0:
        raise ValueError("confidences 不能为空")
    if conf.size != obs.size:
        raise ValueError(f"长度不一致: {conf.size} vs {obs.size}")
    if conf.min() < -1e-12 or conf.max() > 1 + 1e-12:
        raise ValueError(
            f"置信度必须在 [0,1]，实际范围 [{conf.min():.4f}, {conf.max():.4f}]"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins 必须 >= 1，收到 {n_bins}")

    # 等宽分箱：[0, 1/B), [1/B, 2/B), ..., [(B-1)/B, 1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        mask = bin_index == b
        if not mask.any():
            continue
        weight = mask.sum() / conf.size
        ece += weight * abs(obs[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_table(
    confidences: Any,
    correct: Any,
    n_bins: int = 15,
) -> list[dict[str, float]]:
    """生成可靠性图（reliability diagram）所需的逐箱统计。

    返回每个非空箱的 {bin_lower, bin_upper, count, mean_confidence, accuracy}。
    空箱不返回（否则画图时会出现假的 0 点）。
    """
    conf = np.asarray(confidences, dtype=np.float64).ravel()
    obs = np.asarray(correct).ravel().astype(np.float64)
    if conf.size != obs.size:
        raise ValueError(f"长度不一致: {conf.size} vs {obs.size}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)

    rows: list[dict[str, float]] = []
    for b in range(n_bins):
        mask = bin_index == b
        if not mask.any():
            continue
        rows.append({
            "bin_lower": float(edges[b]),
            "bin_upper": float(edges[b + 1]),
            "count": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()),
            "accuracy": float(obs[mask].mean()),
        })
    return rows


def maximum_calibration_error(
    confidences: Any,
    correct: Any,
    n_bins: int = 15,
) -> float:
    """最大校准误差（MCE）：最差那一箱的 |acc − conf|。

    与 ECE 的区别：ECE 按样本数加权（大箱影响大），MCE 只看最坏的箱。
    两者一起看，可以区分"整体偏移"与"局部极端不校准"。
    """
    rows = reliability_table(confidences, correct, n_bins)
    if not rows:
        raise ValueError("没有非空分箱")
    return float(max(abs(r["accuracy"] - r["mean_confidence"]) for r in rows))


# ---------------------------------------------------------------------------
# 4. 不确定度
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(
    values: Any,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """对一组数的均值做 bootstrap 置信区间。

    典型用途：把 95 个 (腐蚀, severity) 条件当作重采样的单位，
    得到 MCA 在"条件抽样"意义下的不确定度。

    注意
    ----
    这**不是**模型间比较的检验。比较两个模型时应当用**配对** bootstrap
    （同一批条件上取差值再重采样），否则会低估差异的方差。

    参数
    ----
    values : 一维数据。
    n_boot : 重采样次数。
    alpha : 显著性水平；0.05 对应 95% 区间。
    seed : 随机种子，保证可复现。

    返回
    ----
    (lower, upper) 百分位区间。
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("values 不能为空")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha 必须在 (0,1)，收到 {alpha}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)

    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


# ---------------------------------------------------------------------------
# 5. 一次性汇总
# ---------------------------------------------------------------------------
def summarize_corruption_results(
    cell_accuracy: Any,
    reference_cell_accuracy: Any | None = None,
    corruption_names: list[str] | None = None,
    bootstrap: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """把一个模型的 (C, S) 准确率矩阵汇总成结构化结果。

    返回的字典会直接写进 `runs/<run_id>/metrics.json`，
    因此键名要稳定（下游脚本按名字取值）。

    参数
    ----
    cell_accuracy : (C, S) 准确率矩阵。
    reference_cell_accuracy : 可选；给出时额外计算 rCE。
    corruption_names : 可选；给出时在逐腐蚀结果里附上名字。
    bootstrap : 是否计算 MCA 的 bootstrap 区间（2000 次，约几十毫秒）。
    seed : bootstrap 的随机种子。
    """
    arr = as_cell_matrix(cell_accuracy)
    n_corr, n_sev = arr.shape

    result: dict[str, Any] = {
        "n_corruptions": int(n_corr),
        "n_severities": int(n_sev),
        "mca": mean_corruption_accuracy(arr),        # 百分数
        "mce_raw": mean_corruption_error(arr),       # 百分点
        "per_corruption_error": per_corruption_error(arr).tolist(),
        "severity_accuracy": severity_curve(arr).tolist(),
    }

    if corruption_names is not None:
        if len(corruption_names) != n_corr:
            raise ValueError(
                f"corruption_names 长度 {len(corruption_names)} 与行数 {n_corr} 不一致"
            )
        result["corruption_names"] = list(corruption_names)

    if reference_cell_accuracy is not None:
        rce_value, rce_vector = relative_corruption_error(arr, reference_cell_accuracy)
        result["rce"] = rce_value
        result["rce_per_corruption"] = rce_vector.tolist()

    if bootstrap:
        lo, hi = bootstrap_mean_ci(arr.ravel() * 100.0, seed=seed)
        result["mca_bootstrap_ci95"] = [lo, hi]

    return result
