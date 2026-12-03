"""tests/test_smoke.py

用途
----
T1 的验收测试。这些测试回答一个问题：
    "这个环境是否真的具备做本项目实验的最低条件？"

设计原则
--------
1. 每个测试都对应 ENVIRONMENT_REPORT.md 里的一个具体风险，不是"为了有测试而测试"：
     * test_cuda_available          -> B1（CPU-only torch）
     * test_matplotlib_can_save_png -> B2（numpy 2.x 与 matplotlib ABI 不兼容）
     * test_seed_reproducibility    -> 所有实验的可复现性前提
2. 宁可让测试**失败**，也不要让它"被跳过而假装通过"。
   本项目的 T1 验收标准就是 CUDA 必须可用；如果用 skipif 跳过，
   那么在任何机器上测试都会是绿的，这个测试就失去了意义。
3. 不做耗时的性能测试（那属于 scripts/01_probe_env.py 的职责），
   测试套件应该在几秒内跑完。

运行
----
    .venv\\Scripts\\python.exe -m pytest tests -v
"""

from __future__ import annotations

import sys

import pytest


# ---------------------------------------------------------------------------
# 环境基线
# ---------------------------------------------------------------------------
def test_python_is_312() -> None:
    """torch 的 wheel 是按 CPython 3.12 (cp312) 标签装的，版本必须一致。"""
    assert sys.version_info[:2] == (3, 12), f"期望 3.12，实际 {sys.version_info[:2]}"


def test_cuda_available() -> None:
    """B1 验收：GPU 必须真正可用。

    这里刻意不用 skipif。如果 CUDA 不可用，训练会静默退化到 CPU 上跑
    10-20 倍的时间，这种"看起来在跑"的失败比直接报错更危险。
    """
    import torch

    assert torch.cuda.is_available(), (
        "CUDA 不可用。当前 torch 可能是 CPU 构建："
        f" torch={torch.__version__}, cuda_build={torch.version.cuda}"
    )
    assert torch.cuda.device_count() >= 1


def test_gpu_compute_capability_is_sm89() -> None:
    """记录并校验显卡计算能力。

    RTX 4050 Laptop 应为 sm_89 (Ada)。这个断言的作用不是"限制只能用这张卡"，
    而是：一旦有人换了机器，测试会立刻提示"环境变了，需重新核对 wheel 与预算"。
    """
    import torch

    major, minor = torch.cuda.get_device_capability(0)
    assert (major, minor) == (8, 9), f"期望 sm_89，实际 sm_{major}{minor}"


def test_gpu_matmul_matches_cpu() -> None:
    """GPU 算得对不对：同一组输入，GPU 与 CPU 的矩阵乘结果应在数值误差内一致。

    这能抓出"驱动/运行时装错导致结果错乱"这类隐蔽故障。
    """
    import torch

    torch.manual_seed(0)
    a = torch.randn(256, 256)
    b = torch.randn(256, 256)

    expected = a @ b
    actual = (a.cuda() @ b.cuda()).cpu()

    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# 可复现性
# ---------------------------------------------------------------------------
def test_seed_reproducibility_torch() -> None:
    import torch

    torch.manual_seed(1234)
    first = torch.rand(16)
    torch.manual_seed(1234)
    second = torch.rand(16)

    assert torch.equal(first, second)


def test_seed_reproducibility_numpy() -> None:
    import numpy as np

    np.random.seed(1234)
    first = np.random.rand(16)
    np.random.seed(1234)
    second = np.random.rand(16)

    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# B2 验收：绘图可用
# ---------------------------------------------------------------------------
def test_matplotlib_can_save_png(tmp_path) -> None:
    """B2 验收：matplotlib 必须能真正渲染并保存图片。

    只看 `import matplotlib` 成功是不够的 —— 之前的故障恰恰发生在
    import 阶段的 C 扩展加载。所以这里必须走完"建图 -> 渲染 -> 落盘"全流程，
    并检查文件确实非空。
    """
    import matplotlib

    matplotlib.use("Agg")  # 无显示环境也能出图
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1, 2], [0, 1, 4])
    ax.set_title("smoke")

    out = tmp_path / "smoke.png"
    fig.savefig(out, dpi=50)
    plt.close(fig)

    assert out.exists()
    assert out.stat().st_size > 1000, "生成的 png 过小，可能没有真正渲染成功"


# ---------------------------------------------------------------------------
# 依赖完整性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "module_name",
    ["numpy", "scipy", "pandas", "skimage", "cv2", "yaml", "tqdm", "tabulate", "torchvision"],
)
def test_dependency_importable(module_name: str) -> None:
    """T3 的腐蚀生成实现会用到 scipy/skimage/cv2，缺任何一个都会卡住。"""
    import importlib

    importlib.import_module(module_name)
