"""RERANK_THRESHOLD 重校扫描（一次性脚本，不进 pytest）

背景：2026-11-30 语料漂移（面试必背/ 入库）后，阈值 0.2 出现 not_in_kb 越界检出 1/4，
Recall@3 71.4%→61.9%。本脚本对 25 条 golden（21 有效 + 4 库外）只做一次
召回 + 融合 + 原始精排打分，然后离线切多档阈值，输出各档的 Recall@3 与越界检出。

用法（项目根目录）：
    HF_HOME=D:/hf_cache HF_HUB_OFFLINE=1 ./.venv/Scripts/python.exe eval/sweep_threshold.py
输出：
    eval/reports/threshold-sweep-2026-12-07.md + .json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import OBSIDIAN_COLLECTION, OBSIDIAN_VAULT_DIR  # noqa: E402
from knowledge.config import config as kconfig  # noqa: E402
from knowledge.hybrid import diversify_by_doc, fuse_documents, get_bm25_retriever  # noqa: E402
from knowledge.vector_store import get_vector_store  # noqa: E402

K = 3          # 生产 top_k
RECALL_N = max(kconfig.RETRIEVE_RECALL_N, K)
TOP_N = K * 3  # 精排截断数（与 retrieve() 生产路径一致）
MAX_PER_DOC = kconfig.RETRIEVE_MAX_PER_DOC
THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

kconfig.RETRIEVE_CACHE_TTL = 0  # 扫描不受缓存影响


def rel_of(doc) -> str:
    meta = doc.metadata or {}
    if meta.get("rel_path"):
        return str(meta["rel_path"]).replace("\\", "/")
    src = str(meta.get("source", ""))
    try:
        return str(Path(src).resolve().relative_to(Path(OBSIDIAN_VAULT_DIR).resolve())).replace("\\", "/")
    except Exception:
        return Path(src).name


def hit(expected, rels) -> bool:
    return any(any(e == r or r.endswith("/" + e) for e in expected) for r in rels)


def main():
    items = [
        json.loads(line)
        for line in (ROOT / "eval/golden_set.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid = [it for it in items if it["expected_docs"]]
    not_in_kb = [it for it in items if not it["expected_docs"]]
    print(f"golden: {len(valid)} valid + {len(not_in_kb)} not_in_kb")

    store = get_vector_store(OBSIDIAN_COLLECTION)
    print(f"collection count: {store.count()}")

    from knowledge.reranker import _get_model

    model = _get_model()

    records = []  # 每条问题：候选列表 [(rel, score)] 按分数降序
    for it in items:
        q = it["question"]
        dense = store.search(q, k=RECALL_N)
        bm25 = get_bm25_retriever(store).search(q, k=RECALL_N)
        candidates = fuse_documents(dense, bm25, top_n=RECALL_N)
        scored = []
        if candidates:
            scores = model.predict([(q, d.page_content) for d in candidates])
            scored = sorted(
                ([rel_of(d), float(s)] for d, s in zip(candidates, scores, strict=True)),
                key=lambda x: -x[1],
            )
        records.append({"q": q, "expected": it["expected_docs"], "scored": scored})
        top1 = f"{scored[0][0]} ({scored[0][1]:.3f})" if scored else "（无候选）"
        print(f"[done] {q[:28]}  top1={top1}")

    # ── 离线切阈值 ──
    grid = {}
    for th in THRESHOLDS:
        hits = 0
        leak = 0
        detail = []
        for rec in records:
            kept = [(r, s) for r, s in rec["scored"] if s >= th][:TOP_N]
            if not rec["expected"]:
                if kept:
                    leak += 1
                detail.append({"q": rec["q"], "leaked": bool(kept),
                               "top": kept[:3]})
            else:
                # 复刻生产路径：阈值过滤 → top9 → 多样性截选 → top3
                docs = kept  # (rel, score) 对；diversity 只需顺序与 doc 分组
                # 按 rel 分组做多样性截选（与 diversify_by_doc 同逻辑，但作用在 rel 上）
                counts, out = {}, []
                for r, s in docs:
                    key = r
                    if counts.get(key, 0) >= MAX_PER_DOC:
                        continue
                    out.append((r, s))
                    counts[key] = counts.get(key, 0) + 1
                    if len(out) >= TOP_N:
                        break
                if len(out) < TOP_N:
                    out = docs[:TOP_N]
                rels3 = [r for r, _ in out[:K]]
                ok = hit(rec["expected"], rels3)
                hits += ok
                detail.append({"q": rec["q"], "hit": ok, "top3": rels3,
                               "scores": [round(s, 3) for _, s in out[:K]]})
        grid[th] = {"recall3": hits, "valid_n": len(valid),
                    "leak": leak, "not_in_kb_n": len(not_in_kb), "detail": detail}

    # ── 报告 ──
    lines = [
        "# RERANK_THRESHOLD 重校扫描（2026-12-07）",
        "",
        f"> 语料：Obsidian collection {store.count()} 切片（含 2026-11-30 前入库的 面试必背/ 等）",
        f"> golden：{len(valid)} 有效 + {len(not_in_kb)} 库外 | 精排模型 bge-reranker-base | 每条只打分一次，阈值离线切",
        "> 复刻生产路径：阈值过滤 → top9 → 多样性截选(max_per_doc=1) → top3",
        "",
        "| 阈值 | Recall@3（有效） | not_in_kb 越界检出 |",
        "|---|---|---|",
    ]
    for th in THRESHOLDS:
        g = grid[th]
        lines.append(f"| {th:.2f} | {g['recall3']}/{g['valid_n']} = {g['recall3']/g['valid_n']:.1%} | {g['leak']}/{g['not_in_kb_n']} |")

    lines += ["", "## 各库外题在 0.2 下的最高分（定位泄漏源）", ""]
    for rec in records:
        if not rec["expected"] and rec["scored"]:
            lines.append(f"- **{rec['q']}**：top1 {rec['scored'][0][0]} = {rec['scored'][0][1]:.3f}")

    lines += ["", "## 有效题 top1 分数分布（看阈值余量）", ""]
    for rec in records:
        if rec["expected"] and rec["scored"]:
            s1 = rec["scored"][0][1]
            lines.append(f"- {s1:.3f}  {rec['q'][:36]}")

    out_md = ROOT / "eval/reports/threshold-sweep-2026-12-07.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "eval/reports/threshold-sweep-2026-12-07.json").write_text(
        json.dumps(grid, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {out_md}")


if __name__ == "__main__":
    main()
