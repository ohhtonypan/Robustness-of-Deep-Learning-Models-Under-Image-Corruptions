"""scripts/01_probe_env.py

用途
----
把"这台机器到底有多能算"从**估算**变成**实测**。

为什么需要这个脚本：
    ROADMAP.md 里所有耗时数字都标着 [INFERENCE]（推断值），例如
    "CIFAR-10 上 ResNet-18 跑 200 epoch 约 45-90 分钟"。这些数字决定了
    整个实验预算（约 35 GPU 小时）。如果估算错了 2 倍，预算就错了 2 倍，
    整个路线图的时间安排都要改。所以必须用一次真实测量把它们替换掉。

这个脚本测量三件东西：
    1. 硬件与软件的真实身份（GPU 型号、计算能力、显存、cuDNN 版本……）
       —— 这些数字会被写进论文与 README，用来描述实验环境。
    2. 矩阵乘的实测吞吐（TFLOPS）—— 衡量 GPU 的有效算力，用于校准耗时估算。
       注意：厂商规格书上的 TFLOPS 是理论峰值，实测通常只有 20%-50%，
       所以我们只相信自己测出来的数。
    3. 随机种子的可复现性 —— 如果同一种子两次采样结果不同，后面所有
       实验结果都无法复现，必须在这里就发现。

输出
----
    * 终端打印一张可读表格
    * results/env_probe.json   （结构化，供后续脚本与报告引用）

用法
----
    .venv\\Scripts\\python.exe scripts\\01_probe_env.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def _gib(num_bytes: int | float) -> float:
    """把字节数换算成 GiB（1024^3 字节），保留两位小数。"""
    return round(float(num_bytes) / (1024 ** 3), 2)


# --------------------------------------------------------------------------
# 1. 环境身份
# --------------------------------------------------------------------------
def collect_environment() -> dict:
    """收集环境事实。

    注意：这里只用 torch 的公开 API，不做任何"猜测"。
    如果 CUDA 不可用，函数依然返回结果（cuda_available=False），
    而不是崩溃 —— 因为"发现 GPU 不可用"本身就是这个脚本要报告的信息。
    """
    import torch

    info: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "torch_num_threads": torch.get_num_threads(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        # TF32 默认对 fp32 矩阵乘/卷积开启，会改变数值精度，
        # 从而影响"可复现性"。必须记录这个状态。
        # 不同 torch 小版本的 API 名称有变化，所以这里做防御性读取。
        try:
            tf32_state = bool(torch.backends.cuda.matmul.allow_tf32)
        except AttributeError:
            tf32_state = "unknown"

        info.update(
            {
                "gpu_name": props.name,
                "gpu_capability": f"{props.major}.{props.minor}",
                "gpu_sm_count": props.multi_processor_count,
                "gpu_total_gib": _gib(props.total_memory),
                "gpu_free_gib": _gib(free_bytes),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "tf32_matmul_enabled": tf32_state,
            }
        )

    return info


# --------------------------------------------------------------------------
# 2. 矩阵乘吞吐
# --------------------------------------------------------------------------
def benchmark_matmul(
    dtype_name: str,
    size: int = 4096,
    warmup: int = 5,
    iters: int = 20,
) -> dict:
    """测量方阵乘法 (size x size) @ (size x size) 的实测吞吐。

    参数
    ----
    dtype_name : "float32" | "float16" | "bfloat16"
    size       : 方阵边长。4096 时单次约 137 GFLOP，足够压住启动开销。
    warmup     : 预热次数。第一次 CUDA kernel 调用包含初始化开销，
                 不计入正式计时，否则会严重低估吞吐。
    iters      : 正式计时次数。

    计时常量
    --------
    一次 N x N 矩阵乘需要约 2*N^3 次浮点运算（每个输出元素做 N 次乘加，
    每次乘加算 2 个 flop）。所以 4096^3*2 ≈ 1.37e11 flop ≈ 137 GFLOP。

    返回
    ----
    {"dtype", "ms_per_matmul", "tflops"}
    """
    import torch

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]

    device = torch.device("cuda")
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)

    for _ in range(warmup):
        torch.mm(a, b)
    torch.cuda.synchronize()

    # 用 CUDA Event 计时（比 time.perf_counter 更准：GPU 是异步执行的，
    # 主机端计时会把排队时间算进去）
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        torch.mm(a, b)
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / iters
    flops = 2.0 * (size ** 3)
    tflops = flops / (ms * 1e-3) / 1e12

    del a, b
    torch.cuda.empty_cache()
    return {"dtype": dtype_name, "size": size, "ms_per_matmul": round(ms, 3), "tflops": round(tflops, 2)}


# --------------------------------------------------------------------------
# 3. 种子可复现性
# --------------------------------------------------------------------------
def check_seed_reproducibility(seed: int = 1234) -> dict:
    """验证"同一个种子 -> 同一串随机数"。

    这是所有实验可复现的前提。如果这里是 False，后面所有"同 seed 重跑"
    的对照实验都没有意义，必须先停下来修。
    """
    import numpy as np
    import torch

    torch.manual_seed(seed)
    t1 = torch.rand(8)
    torch.manual_seed(seed)
    t2 = torch.rand(8)

    np.random.seed(seed)
    n1 = np.random.rand(8)
    np.random.seed(seed)
    n2 = np.random.rand(8)

    return {
        "seed": seed,
        "torch_reproducible": bool(torch.equal(t1, t2)),
        "numpy_reproducible": bool(np.array_equal(n1, n2)),
    }


# --------------------------------------------------------------------------
# 4. 依赖健康度
# --------------------------------------------------------------------------
def check_dependency_health() -> dict:
    """逐个真实 import 关键库，记录版本。

    这是为了直接验证 ENVIRONMENT_REPORT.md 里的 B2（matplotlib 坏掉）
    是否已经修复 —— 不靠"应该好了"，靠真实 import 结果。
    """
    import importlib

    modules = [
        "numpy", "scipy", "pandas", "matplotlib", "skimage", "cv2",
        "yaml", "tqdm", "tabulate", "torch", "torchvision",
    ]
    health: dict = {}
    for name in modules:
        try:
            mod = importlib.import_module(name)
            health[name] = {"ok": True, "version": getattr(mod, "__version__", "?")}
        except Exception as exc:  # noqa: BLE001 - 故意捕获一切，用来报告
            health[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return health


# --------------------------------------------------------------------------
# 5. 打印与保存
# --------------------------------------------------------------------------
def print_report(env: dict, matmul: list[dict], seeds: dict, health: dict) -> None:
    print("=" * 66)
    print(" 环境探针报告 (scripts/01_probe_env.py)")
    print("=" * 66)

    print("\n[1] 环境身份")
    for key in (
        "python", "executable", "platform", "cpu_count_logical",
        "torch", "torch_cuda_build", "cudnn", "cuda_available", "torch_num_threads",
    ):
        print(f"    {key:22s} {env.get(key)}")
    if env.get("cuda_available"):
        for key in (
            "gpu_name", "gpu_capability", "gpu_sm_count", "gpu_total_gib",
            "gpu_free_gib", "bf16_supported", "tf32_matmul_enabled",
        ):
            print(f"    {key:22s} {env.get(key)}")

    print("\n[2] 矩阵乘实测吞吐（4096x4096）")
    if matmul:
        print(f"    {'dtype':12s} {'ms/matmul':>12s} {'TFLOPS':>10s}")
        for row in matmul:
            print(f"    {row['dtype']:12s} {row['ms_per_matmul']:12.3f} {row['tflops']:10.2f}")
    else:
        print("    跳过（CUDA 不可用）")

    print("\n[3] 种子可复现性")
    print(f"    torch 同种子结果一致 : {seeds['torch_reproducible']}")
    print(f"    numpy 同种子结果一致 : {seeds['numpy_reproducible']}")

    print("\n[4] 依赖健康度")
    for name, st in health.items():
        mark = "OK  " if st["ok"] else "FAIL"
        detail = st.get("version", st.get("error", ""))
        print(f"    {mark} {name:14s} {detail}")

    print("\n" + "=" * 66)


def main() -> int:
    env = collect_environment()

    matmul: list[dict] = []
    if env["cuda_available"]:
        for dtype_name in ("float32", "float16", "bfloat16"):
            matmul.append(benchmark_matmul(dtype_name))

    seeds = check_seed_reproducibility()
    health = check_dependency_health()

    print_report(env, matmul, seeds, health)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "env_probe.json"
    payload = {
        "environment": env,
        "matmul_benchmark": matmul,
        "seed_reproducibility": seeds,
        "dependency_health": health,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已保存: {out_path}")

    # 退出码约定：只有"必须为真"的两件事不成立时才失败，
    # 这样这个脚本可以放在 CI / 安装流程里当验收门。
    problems = []
    if not env["cuda_available"]:
        problems.append("CUDA 不可用（B1 未修复）")
    if not seeds["torch_reproducible"] or not seeds["numpy_reproducible"]:
        problems.append("同种子无法复现随机数")
    bad = [n for n, st in health.items() if not st["ok"]]
    if bad:
        problems.append("依赖导入失败: " + ", ".join(bad))

    if problems:
        print("\n[验收未通过]")
        for p in problems:
            print("  - " + p)
        return 1

    print("\n[验收通过] CUDA 可用、种子可复现、全部依赖可导入。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
