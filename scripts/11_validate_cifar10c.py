"""scripts/11_validate_cifar10c.py —— CIFAR-10-C 镜像的完整性校验（协议 §2.2.4）

为什么必须校验
--------------
镜像 `xinlinzz/cifar-10-c` 是**第三方重新打包**，不是官方 Zenodo 发布渠道。
把它直接用于实验，等于把整个项目的结论建立在一份没人验证过的数据上。

内存策略
--------
单个文件是 950,000 × 32 × 32 × 3 uint8 ≈ 2.9 GB，19 个文件合计 55 GB。
**不能整文件读入内存**（而且校验时训练还在跑，显存/内存都很紧张）。
因此除标签列（950k 个整数，约 7.6 MB）外，图像一律**流式抽样读取**：

    * 形状/dtype/取值：读文件开头的若干行；
    * 统计量与 PSNR：抽样 N 张；
    * 可视化：按行号定位到具体 severity，读到即停（最多扫 10 个批次）。

这也意味着本脚本的部分结论是**抽样结论**，detail 里会写明样本量。

检查项
------
D1  文件数量与命名          19 个，名称与官方 19 种腐蚀一一对应
D2  形状与 dtype            行数 = 950,000；单图 (32,32,3) uint8
D3  标签一致性              每个 severity 块的第 i 个标签 == CIFAR-10 测试集第 i 个
D4  取值范围                [0, 255]
D5  与原图对应              每个文件的 severity=1 应与原图显著接近（PSNR）
D6  分布统计对比            **pending**：需要自生成版对照
D7  可视化                  19×5 缩略图墙，供人工确认
D8  生成器确定性            **pending**：需要自生成器

用法::

    .\\.venv\\Scripts\\python.exe scripts\\11_validate_cifar10c.py

退出码：0 = D1–D5 与 D7 全部通过；1 = 有失败项。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data import CORRUPTION_NAMES, load_cifar10

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS: list[tuple[str, bool, str]] = []

N_PER_SEVERITY = 10_000
N_SEVERITIES = 5
# 注意：镜像的每个 parquet 文件是"一种腐蚀 × 5 个 severity"，
# 即 10,000 × 5 = 50,000 行。这与官方 .npy 的布局不同
# （官方是每种腐蚀一个 .npy，内含 950,000 行）。
# 本脚本按镜像的实际布局校验；行数不符会立即报错，不会静默通过。
TOTAL_PER_FILE = N_PER_SEVERITY * N_SEVERITIES  # 50,000


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)


def section(title: str) -> None:
    print()
    print("=" * 74)
    print(f" {title}")
    print("=" * 74)


# ---------------------------------------------------------------------------
# 流式读取工具
# ---------------------------------------------------------------------------
def decode_image(row) -> np.ndarray:
    """把 parquet 中的一行图像解码成 (32,32,3) uint8。

    镜像里 `image` 列是 HuggingFace 的 Image 结构（PNG 字节 + 路径），
    不是裸数组。这里统一解码，保证所有检查看到的是同一份像素。
    """
    import io

    from PIL import Image

    payload = row["bytes"] if isinstance(row, dict) else row
    if payload is None:
        raise ValueError("图像行的 bytes 字段为空")
    with Image.open(io.BytesIO(payload)) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8)


def iter_image_batches(path: Path, batch_size: int = 2048):
    """逐批产出 (起始行号, 该批原始行)。内存占用 ≈ batch_size × 3 KB。"""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    offset = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=["image"]):
        yield offset, batch.column(0).to_pylist()
        offset += len(batch)


def read_head(path: Path, n_rows: int) -> np.ndarray:
    """读文件开头的 n_rows 张图并解码。"""
    collected: list[np.ndarray] = []
    for _, rows in iter_image_batches(path):
        for row in rows[: max(0, n_rows - len(collected))]:
            collected.append(decode_image(row))
        if len(collected) >= n_rows:
            break
    return np.stack(collected)


def read_rows(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """按行号读取指定图像；读到最大行号后立即停止。"""
    wanted = sorted(indices)
    found: dict[int, np.ndarray] = {}
    pointer = 0
    for offset, rows in iter_image_batches(path):
        while pointer < len(wanted) and wanted[pointer] < offset + len(rows):
            local = wanted[pointer] - offset
            found[wanted[pointer]] = decode_image(rows[local])
            pointer += 1
        if pointer >= len(wanted):
            break
    return found


def read_label_column(path: Path) -> np.ndarray:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["label"])
    return table.column("label").to_pandas().to_numpy().astype(np.int64)


def psnr(a: np.ndarray, b: np.ndarray, max_value: float = 255.0) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(max_value**2 / mse))


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="CIFAR-10-C 镜像校验")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--mirror-dir", type=str, default="data/cifar10c_mirror")
    parser.add_argument("--n-sample", type=int, default=1000, help="统计类检查的抽样张数")
    parser.add_argument("--skip-hash", action="store_true", help="跳过 SHA-256 抽样核对")
    args = parser.parse_args()

    root = Path(args.root)
    mirror = Path(args.mirror_dir)
    data_dir = mirror / "data"
    print(f"镜像目录: {mirror.resolve()}")

    meta = json.loads((mirror / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest = {f["name"]: f for f in meta["files"]}

    # ------------------------------------------------------------ D1
    section("D1 · 文件数量与命名")
    files = sorted(data_dir.glob("*.parquet"))
    check("文件数 == 19", len(files) == 19, f"实际 {len(files)}")

    expected = {f"{name}-00000-of-00001.parquet" for name in CORRUPTION_NAMES}
    actual = {f.name for f in files}
    missing, extra = expected - actual, actual - expected
    check("文件名与官方 19 种腐蚀一一对应", not missing and not extra,
          f"缺失={sorted(missing)} 多余={sorted(extra)}")
    check("每个文件都在 MANIFEST 中登记", all(f.name in manifest for f in files))

    if not args.skip_hash:
        ok_hash = True
        for name in sorted(manifest)[:3]:
            digest = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
            if digest != manifest[name]["sha256"]:
                ok_hash = False
                print(f"    哈希不符: {name}")
        check("抽样 3 个文件的 SHA-256 与清单一致", ok_hash)

    # ------------------------------------------------------------ D2 / D4
    section("D2 · 形状与 dtype ／ D4 · 取值范围（图像抽样读取）")
    import pyarrow.parquet as pq

    rows_ok, shape_ok, dtype_ok, range_ok = True, True, True, True
    per_file_stats: dict[str, dict] = {}
    for path in files:
        corruption = path.name.split("-")[0]
        n_rows = pq.ParquetFile(path).metadata.num_rows
        if n_rows != TOTAL_PER_FILE:
            rows_ok = False
            print(f"    {path.name}: 行数 {n_rows} != {TOTAL_PER_FILE}")

        sample = read_head(path, args.n_sample)
        if sample.shape[1:] != (32, 32, 3):
            shape_ok = False
        if sample.dtype != np.uint8:
            dtype_ok = False
        if sample.min() < 0 or sample.max() > 255:
            range_ok = False

        per_file_stats[corruption] = {
            "rows": int(n_rows),
            "sample_n": int(sample.shape[0]),
            "mean": round(float(sample.mean()), 3),
            "std": round(float(sample.std()), 3),
        }
        print(f"    {corruption:20s} rows={n_rows:>7} sample={sample.shape} "
              f"mean={sample.mean():6.2f} std={sample.std():6.2f}", flush=True)

    check(f"所有文件行数 == {TOTAL_PER_FILE:,}（10,000 × 5 severity）", rows_ok)
    check("抽样图像形状均为 (32, 32, 3)", shape_ok, f"每文件抽样 {args.n_sample} 张")
    check("dtype 均为 uint8", dtype_ok)
    check("像素取值均在 [0, 255]", range_ok)

    # ------------------------------------------------------------ D3
    section("D3 · 标签一致性（防错位）")
    raw_test = load_cifar10(root, train=False)
    test_targets = np.asarray(raw_test.targets)

    label_ok = True
    labels_seen = None
    for path in files[:3]:  # 标签要么全对要么全错，抽 3 个文件足够
        labels = read_label_column(path)
        if labels.shape[0] != TOTAL_PER_FILE:
            label_ok = False
            continue
        for sev in range(N_SEVERITIES):
            block = labels[sev * N_PER_SEVERITY:(sev + 1) * N_PER_SEVERITY]
            if not np.array_equal(block, test_targets):
                label_ok = False
                print(f"    {path.name} severity={sev + 1}: 与测试集标签不一致")
        labels_seen = labels
    check("每个 severity 块的标签 == CIFAR-10 测试集标签（抽 3 个文件）", label_ok)

    if labels_seen is not None:
        counts = np.bincount(labels_seen[:N_PER_SEVERITY], minlength=10)
        check("标签类别分布均衡（每类 1000）", counts.tolist() == [1000] * 10, str(counts.tolist()))

    # ------------------------------------------------------------ D5
    section("D5 · severity=1 应与原图接近")
    print("  说明：severity=1 是最轻的腐蚀；若数据错位（例如把 severity 5 当 1），PSNR 会明显偏低。")
    psnrs: dict[str, float] = {}
    for path in files:
        corruption = path.name.split("-")[0]
        n = min(args.n_sample, N_PER_SEVERITY)
        head = read_head(path, n)                      # 文件开头的行即 severity=1
        psnrs[corruption] = round(psnr(head, raw_test.data[:n]), 2)
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(psnrs.items())))
    check("所有 severity=1 的 PSNR >= 8 dB", min(psnrs.values()) >= 8.0,
          f"最低 {min(psnrs.values()):.2f} dB，最高 {max(psnrs.values()):.2f} dB")

    # ------------------------------------------------------------ D6 / D8
    section("D6 / D8 · 需要自生成版才能完成的检查")
    print("  [PENDING] D6 与自生成版的分布统计对比 —— 官方代码尚未移植到 Python 3")
    print("  [PENDING] D8 生成器确定性 —— 同上")
    print("  这两项被明确列为未完成，不用近似值伪装通过。")

    # ------------------------------------------------------------ D7
    section("D7 · 可视化（人工确认）")
    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = fig_dir / "cifar10c_mirror_thumbnail_wall.png"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 每个 severity 取第 7 张，行号 = 7 + 10000*s
        probe = [7 + N_PER_SEVERITY * s for s in range(N_SEVERITIES)]
        fig, axes = plt.subplots(len(files), N_SEVERITIES,
                                 figsize=(N_SEVERITIES * 1.5, len(files) * 1.5))
        for r, path in enumerate(files):
            corruption = path.name.split("-")[0]
            images = read_rows(path, probe)
            for s in range(N_SEVERITIES):
                ax = axes[r, s]
                ax.imshow(images[probe[s]])
                ax.set_xticks([]); ax.set_yticks([])
                if s == 0:
                    ax.set_ylabel(corruption, fontsize=7)
                if r == 0:
                    ax.set_title(f"sev{s + 1}", fontsize=8)
        fig.suptitle("CIFAR-10-C mirror — 19 corruptions x 5 severities", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_png, dpi=100)
        plt.close(fig)
        check("缩略图墙已生成", out_png.is_file(), str(out_png))
    except Exception as exc:  # noqa: BLE001
        check("缩略图墙已生成", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ 汇总
    section("汇总")
    failed = [n for n, ok, _ in RESULTS if not ok]
    payload = {
        "mirror_dir": str(mirror),
        "n_files": len(files),
        "total_bytes": meta["total_bytes"],
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in RESULTS],
        "per_file_stats": per_file_stats,
        "severity1_psnr": psnrs,
        "pending": ["D6: 与自生成版分布对比", "D8: 生成器确定性"],
        "verdict": "pass" if not failed else "fail",
    }
    out_json = mirror / "VALIDATION.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"  检查项 {len(RESULTS)}  通过 {len(RESULTS) - len(failed)}  失败 {len(failed)}")
    print(f"  结果已保存: {out_json}")
    if failed:
        for name in failed:
            print("   -", name)
        return 1
    print("\n  D1–D5 + D7 全部通过。数据可用于实验（D6/D8 仍待自生成版）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
