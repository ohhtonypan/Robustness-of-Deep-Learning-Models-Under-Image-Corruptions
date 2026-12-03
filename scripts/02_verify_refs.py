"""scripts/02_verify_refs.py

用途
----
把文献元数据从"我记得"变成"机器从权威源查到、可复核"。

为什么必须这么做（PROJECT_RULES.md 规则 4）
------------------------------------------
凭记忆写引用是科研写作里最容易犯、也最难被发现的错误：
标题少一个词、年份差一年、会议记成期刊 —— 这些都不会让报告读起来哪里不对，
但只要审稿人点开链接，可信度就没了。

本脚本的做法
------------
对每个候选论文标题，向两个**事实来源**查询，取回结构化元数据：

  1. **arXiv API**（export.arxiv.org）
     论文原文的官方元数据：arXiv ID、标题、全部作者、首次提交日期、摘要、
     DOI（若作者登记过）、journal-ref。
     这是"一手来源"——直接从论文本身派生。

  2. **OpenAlex API**（api.openalex.org）
     独立的书目数据库，用于确认**发表venue与年份**（arXiv 预印本本身不含会议信息）。

然后用标题相似度做一致性校验：如果查到的标题与预期标题差异过大，
说明匹配错了，标为 `mismatch` 而不是硬塞进去。

输出
----
    results/references_raw.json   （原始查询结果，全部保留，供人工复核）

人工复核后，再据此手写 docs/reference_list.md。
**本脚本不生成任何评论性文字** —— 它只负责事实，不负责判断。

用法
----
    .venv\\Scripts\\python.exe scripts\\02_verify_refs.py
    .venv\\Scripts\\python.exe scripts\\02_verify_refs.py --topics 1 2   # 只查部分主题
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

ARXIV_API = "https://export.arxiv.org/api/query"
OPENALEX_API = "https://api.openalex.org/works"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# arXiv 的公平使用要求请求间隔 >= 3 秒。
ARXIV_SLEEP_SECONDS = 3.0
# 标题相似度低于该阈值即视为"匹配错误"，不采信。
TITLE_MATCH_THRESHOLD = 0.82

USER_AGENT = "icr-literature-verify/1.0 (academic literature verification; contact: local user)"


# ===========================================================================
# 待核验的论文清单
# ===========================================================================
# 说明：这里的 "expected_arxiv" 是我记忆中认为的 arXiv 编号，
#       **仅用于交叉核对**。脚本不会用它去查询，只会在结果里对比，
#       不一致时会打上 "arxiv_id_mismatch" 标记。
CANDIDATES = [
    # ---------------- 主题 1：Deep Learning Robustness ----------------
    {"key": "szegedy2014", "topic": 1,
     "title": "Intriguing properties of neural networks",
     "expected_arxiv": "1312.6199", "expected_venue": "ICLR", "expected_year": 2014},
    {"key": "goodfellow2015", "topic": 1,
     "title": "Explaining and Harnessing Adversarial Examples",
     "expected_arxiv": "1412.6572", "expected_venue": "ICLR", "expected_year": 2015},
    {"key": "madry2018", "topic": 1,
     "title": "Towards Deep Learning Models Resistant to Adversarial Attacks",
     "expected_arxiv": "1706.06083", "expected_venue": "ICLR", "expected_year": 2018},
    {"key": "hendrycks2019", "topic": 1,
     "title": "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations",
     "expected_arxiv": "1903.12261", "expected_venue": "ICLR", "expected_year": 2019},
    {"key": "geirhos2019", "topic": 1,
     "title": "ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness",
     "expected_arxiv": "1811.12231", "expected_venue": "ICLR", "expected_year": 2019},
    {"key": "djolonga2021", "topic": 1,
     "title": "On Robustness and Transferability of Convolutional Neural Networks",
     "expected_arxiv": "2007.08558", "expected_venue": "CVPR", "expected_year": 2021},
    {"key": "croce2021", "topic": 1,
     "title": "RobustBench: a standardized adversarial robustness benchmark",
     "expected_arxiv": "2010.09670", "expected_venue": "NeurIPS Datasets and Benchmarks", "expected_year": 2021},
    {"key": "taori2020", "topic": 1,
     "title": "Measuring Robustness to Natural Distribution Shifts in Image Classification",
     "expected_arxiv": "2007.00644", "expected_venue": "NeurIPS", "expected_year": 2020},

    # ---------------- 主题 2：CIFAR-10-C / 分布偏移基准 ----------------
    {"key": "hendrycks2021manyfaces", "topic": 2,
     "title": "The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization",
     "expected_arxiv": "2006.16241", "expected_venue": "ICCV", "expected_year": 2021},
    {"key": "koh2021wilds", "topic": 2,
     "title": "WILDS: A Benchmark of in-the-Wild Distribution Shifts",
     "expected_arxiv": "2012.07421", "expected_venue": "ICML", "expected_year": 2021},
    {"key": "recht2019", "topic": 2,
     "title": "Do ImageNet Classifiers Generalize to ImageNet?",
     "expected_arxiv": "1902.10811", "expected_venue": "ICML", "expected_year": 2019},

    # ---------------- 主题 3：Data Augmentation for Robustness ----------------
    {"key": "rusak2020", "topic": 3,
     "title": "A Simple Way to Make Neural Networks Robust Against Diverse Image Corruptions",
     "expected_arxiv": "2001.06057", "expected_venue": "ECCV", "expected_year": 2020},
    {"key": "cubuk2019autoaugment", "topic": 3,
     "title": "AutoAugment: Learning Augmentation Strategies From Data",
     "expected_arxiv": "1805.09501", "expected_venue": "CVPR", "expected_year": 2019},
    {"key": "cubuk2020randaugment", "topic": 3,
     "title": "RandAugment: Practical Automated Data Augmentation with a Reduced Search Space",
     "expected_arxiv": "1909.13719", "expected_venue": "CVPR Workshops / NeurIPS", "expected_year": 2020},
    {"key": "yin2019fourier", "topic": 3,
     "title": "A Fourier Perspective on Model Robustness in Computer Vision",
     "expected_arxiv": "1906.08988", "expected_venue": "NeurIPS", "expected_year": 2019},

    # ---------------- 主题 4：MixUp ----------------
    {"key": "zhang2018mixup", "topic": 4,
     "title": "mixup: Beyond Empirical Risk Minimization",
     "expected_arxiv": "1710.09412", "expected_venue": "ICLR", "expected_year": 2018},
    {"key": "verma2019manifold", "topic": 4,
     "title": "Manifold Mixup: Better Representations by Interpolating Hidden States",
     "expected_arxiv": "1806.05236", "expected_venue": "ICML", "expected_year": 2019},
    {"key": "yun2019cutmix", "topic": 4,
     "title": "CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features",
     "expected_arxiv": "1905.04899", "expected_venue": "ICCV", "expected_year": 2019},
    {"key": "thulasidasan2019", "topic": 4,
     "title": "On Mixup Training: Improved Calibration and Predictive Uncertainty for Deep Neural Networks",
     "expected_arxiv": "1905.11001", "expected_venue": "NeurIPS", "expected_year": 2019},

    # ---------------- 主题 5：AugMix ----------------
    {"key": "hendrycks2020augmix", "topic": 5,
     "title": "AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty",
     "expected_arxiv": "1912.02781", "expected_venue": "ICLR", "expected_year": 2020},

    # ---------------- 主题 6：Neural Network Calibration ----------------
    {"key": "guo2017", "topic": 6,
     "title": "On Calibration of Modern Neural Networks",
     "expected_arxiv": "1706.04599", "expected_venue": "ICML", "expected_year": 2017},
    {"key": "ovadia2019", "topic": 6,
     "title": "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift",
     "expected_arxiv": "1906.02530", "expected_venue": "NeurIPS", "expected_year": 2019},
    {"key": "minderer2021", "topic": 6,
     "title": "Revisiting the Calibration of Modern Neural Networks",
     "expected_arxiv": "2106.07998", "expected_venue": "NeurIPS", "expected_year": 2021},
    {"key": "hendrycks2017baseline", "topic": 6,
     "title": "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks",
     "expected_arxiv": "1610.02136", "expected_venue": "ICLR", "expected_year": 2017},
]


# ===========================================================================
# HTTP 工具
# ===========================================================================
def _fetch(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def title_similarity(a: str, b: str) -> float:
    """归一化后比较两个标题的相似度（0~1）。

    用 SequenceMatcher 而不是精确匹配，因为 arXiv 上的标题常有大小写、
    标点、副标题的细微差异（例如 "MixUp" vs "mixup"）。
    """
    def norm(s: str) -> str:
        return "".join(ch.lower() for ch in s if ch.isalnum() or ch == " ").replace("  ", " ").strip()

    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


# ===========================================================================
# arXiv
# ===========================================================================
def query_arxiv(title: str) -> dict:
    """按标题短语检索 arXiv，返回最佳匹配的元数据。

    返回结构里的 `similarity` 是判定是否采信的唯一依据：
    相似度不足就标 status='unverified'，绝不"凑一个看起来对的"。
    """
    phrase = urllib.parse.quote(f'ti:"{title}"')
    url = f"{ARXIV_API}?search_query={phrase}&max_results=5"
    try:
        raw = _fetch(url)
    except Exception as exc:  # noqa: BLE001
        return {"status": "query_failed", "error": f"{type(exc).__name__}: {exc}"}

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        return {"status": "parse_failed", "error": str(exc)}

    entries = root.findall(f"{ATOM}entry")
    if not entries:
        return {"status": "not_found"}

    best = None
    for entry in entries:
        got_title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        sim = title_similarity(title, got_title)
        if best is None or sim > best["similarity"]:
            best = {
                "similarity": round(sim, 3),
                "title": got_title,
                "arxiv_id": (entry.findtext(f"{ATOM}id") or "").rsplit("/", 1)[-1],
                "authors": [a.findtext(f"{ATOM}name") for a in entry.findall(f"{ATOM}author")],
                "published": entry.findtext(f"{ATOM}published"),
                "updated": entry.findtext(f"{ATOM}updated"),
                "doi": entry.findtext(f"{ARXIV_NS}doi"),
                "journal_ref": entry.findtext(f"{ARXIV_NS}journal_ref"),
                "comment": entry.findtext(f"{ARXIV_NS}comment"),
                "abstract": " ".join((entry.findtext(f"{ATOM}summary") or "").split()),
            }

    best["status"] = "ok" if best["similarity"] >= TITLE_MATCH_THRESHOLD else "low_similarity"
    return best


# ===========================================================================
# OpenAlex
# ===========================================================================
def query_openalex(title: str) -> dict:
    """查 OpenAlex 确认发表venue / 年份 / DOI。"""
    params = urllib.parse.urlencode({"search": title, "per-page": 5})
    url = f"{OPENALEX_API}?{params}"
    try:
        raw = _fetch(url)
        payload = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return {"status": "query_failed", "error": f"{type(exc).__name__}: {exc}"}

    results = payload.get("results") or []
    if not results:
        return {"status": "not_found"}

    best = None
    for work in results:
        got_title = work.get("title") or ""
        sim = title_similarity(title, got_title)
        if best is None or sim > best["similarity"]:
            loc = work.get("primary_location") or {}
            source = loc.get("source") or {}
            best = {
                "similarity": round(sim, 3),
                "title": got_title,
                "publication_year": work.get("publication_year"),
                "doi": work.get("doi"),
                "type": work.get("type"),
                "venue": source.get("display_name"),
                "openalex_id": work.get("id"),
                "cited_by_count": work.get("cited_by_count"),
            }

    best["status"] = "ok" if best["similarity"] >= TITLE_MATCH_THRESHOLD else "low_similarity"
    return best


# ===========================================================================
# 主流程
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="核验文献元数据")
    parser.add_argument("--topics", nargs="*", type=int, default=None, help="只查指定主题编号")
    parser.add_argument("--no-openalex", action="store_true", help="跳过 OpenAlex（只查 arXiv）")
    args = parser.parse_args()

    targets = [
        c for c in CANDIDATES
        if args.topics is None or c["topic"] in set(args.topics)
    ]
    print(f"待核验: {len(targets)} 篇")

    records = []
    for idx, cand in enumerate(targets, 1):
        print(f"\n[{idx}/{len(targets)}] {cand['key']}")
        print(f"    预期标题: {cand['title'][:78]}")

        arxiv = query_arxiv(cand["title"])
        print(f"    arXiv   : status={arxiv.get('status')} sim={arxiv.get('similarity')} "
              f"id={arxiv.get('arxiv_id')}")
        time.sleep(ARXIV_SLEEP_SECONDS)  # 遵守 arXiv 的请求间隔要求

        openalex: dict = {"status": "skipped"}
        if not args.no_openalex:
            openalex = query_openalex(cand["title"])
            print(f"    OpenAlex: status={openalex.get('status')} "
                  f"year={openalex.get('publication_year')} venue={openalex.get('venue')}")

        # ---- 交叉核对（只做标记，不修改事实）----
        flags = []
        if arxiv.get("arxiv_id") and cand.get("expected_arxiv") and \
                arxiv["arxiv_id"].split("v")[0] != cand["expected_arxiv"]:
            flags.append(f"arxiv_id_mismatch(expected {cand['expected_arxiv']})")
        if openalex.get("publication_year") and cand.get("expected_year") and \
                abs(int(openalex["publication_year"]) - int(cand["expected_year"])) > 0:
            flags.append(f"year_mismatch(expected {cand['expected_year']})")
        if arxiv.get("status") != "ok":
            flags.append("needs_manual_verification")
        if flags:
            print(f"    !! flags: {', '.join(flags)}")

        records.append({
            "key": cand["key"],
            "topic": cand["topic"],
            "expected": {
                "title": cand["title"],
                "arxiv": cand.get("expected_arxiv"),
                "venue": cand.get("expected_venue"),
                "year": cand.get("expected_year"),
            },
            "arxiv": arxiv,
            "openalex": openalex,
            "flags": flags,
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "references_raw.json"
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    ok = sum(1 for r in records if r["arxiv"].get("status") == "ok")
    flagged = sum(1 for r in records if r["flags"])
    print("\n" + "=" * 62)
    print(f"arXiv 匹配成功: {ok}/{len(records)}   需要人工复核: {flagged}")
    print(f"原始结果已保存: {out}")
    print("=" * 62)
    print("注意：本脚本只产出事实，不产出判断。docs/ 下的评述由人工（我）撰写。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
