"""scripts/10_download_cifar10c.py —— 从镜像获取官方 CIFAR-10-C

背景
----
官方 CIFAR-10-C 发布在 Zenodo（record 2535967），但本机 `zenodo.org`
解析为 0.0.0.0（DNS 阻断）。可用的替代是 HuggingFace 上的第三方镜像
`xinlinzz/cifar-10-c`，通过 `hf-mirror.com` 访问。

**这是第三方重新打包的数据，不是官方发布渠道。**
因此本脚本不只下载，还产出一份清单（含每个文件的 SHA-256 与大小），
供后续 8 项校验（docs/experimental_protocol.md §2.2.4 D1–D8）使用。
**在校验通过之前，这些数据不得用于任何实验。**

用法::

    .\\.venv\\Scripts\\python.exe scripts\\10_download_cifar10c.py

断点续传：已存在的文件会被跳过；大小不符的会被重新下载。
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "cifar10c_mirror"
DATA_DIR = OUT_DIR / "data"

API_URL = "https://hf-mirror.com/api/datasets/xinlinzz/cifar-10-c/tree/main/data"
FILE_URL = "https://hf-mirror.com/datasets/xinlinzz/cifar-10-c/resolve/main/data/{name}"

USER_AGENT = "icr-download/1.0 (research project; CIFAR-10-C mirror fetch)"


def fetch_tree() -> list[dict]:
    """读取镜像的文件列表（名称 + 大小）。"""
    request = urllib.request.Request(API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as resp:
        payload = json.loads(resp.read())
    files = [e for e in payload if e.get("type") == "file" and e["path"].endswith(".parquet")]
    if not files:
        raise RuntimeError("镜像未返回任何 parquet 文件")
    return files


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_one(name: str, expected_size: int) -> dict:
    """下载单个文件；已完整存在则跳过。返回该文件的清单条目。"""
    target = DATA_DIR / name
    if target.is_file() and target.stat().st_size == expected_size:
        print(f"  [skip] {name}  (已存在, {expected_size / 2**20:.1f} MiB)", flush=True)
        return {"name": name, "size": target.stat().st_size, "sha256": sha256_of(target),
                "status": "cached"}

    url = FILE_URL.format(name=name)
    tmp = target.with_suffix(".part")
    t0 = time.perf_counter()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as resp, tmp.open("wb") as out:
        downloaded = 0
        last_report = 0.0
        while True:
            block = resp.read(1 << 16)
            if not block:
                break
            out.write(block)
            downloaded += len(block)
            now = time.perf_counter()
            # 每 20 秒报一次进度，避免刷屏（下载速度约 90 kB/s，单文件要 ~20 分钟）
            if now - last_report > 20:
                rate = downloaded / max(now - t0, 1e-6) / 1024
                print(f"    {name}: {downloaded / 2**20:.1f}/{expected_size / 2**20:.1f} MiB "
                      f"({rate:.0f} kB/s)", flush=True)
                last_report = now

    actual = tmp.stat().st_size
    if actual != expected_size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"大小不符: {name} 期望 {expected_size}，实际 {actual}")

    tmp.replace(target)
    elapsed = time.perf_counter() - t0
    print(f"  [done] {name}  {actual / 2**20:.1f} MiB in {elapsed / 60:.1f} min", flush=True)
    return {"name": name, "size": actual, "sha256": sha256_of(target), "status": "downloaded"}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")
    print("读取镜像文件列表 ...", flush=True)
    files = fetch_tree()
    total = sum(int(f["size"]) for f in files)
    print(f"共 {len(files)} 个文件，合计 {total / 2**30:.2f} GiB", flush=True)

    manifest: list[dict] = []
    t_start = time.perf_counter()
    for index, entry in enumerate(files, 1):
        name = Path(entry["path"]).name
        print(f"\n[{index}/{len(files)}] {name}", flush=True)
        manifest.append(download_one(name, int(entry["size"])))

    elapsed = time.perf_counter() - t_start
    manifest_path = OUT_DIR / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source": "hf-mirror.com/datasets/xinlinzz/cifar-10-c (third-party mirror)",
                "official_source": "Zenodo record 2535967 (blocked on this host)",
                "license": "CC BY 4.0 (official CIFAR-10-C license)",
                "n_files": len(manifest),
                "total_bytes": sum(m["size"] for m in manifest),
                "elapsed_seconds": round(elapsed, 1),
                "files": manifest,
                "note": "校验通过前不得用于实验；见 docs/experimental_protocol.md §2.2.4",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n完成。总耗时 {elapsed / 60:.1f} 分钟。清单: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
