"""反馈样本回流：把用户 👍/👎 评价过的问答导出为 golden set 候选（零 LLM 成本）

数据流：前端点赞/点踩 → message_feedback 表 → 本脚本导出候选 → 人工整理 → 并入 golden_set.jsonl

导出的**不是成品 golden 样本**：expected_docs / answer_points 需人工对照笔记补写，
category / difficulty 也需人工归类——本脚本只负责把「一线用户不满意的问答对」
连同出处（session / 消息 id）捞出来，省掉翻会话历史的手工活。

与 golden_set.jsonl 已有问题原文完全一致的样本标记 already_in_golden=true，整理时可直接跳过。

用法（项目根目录）：
    .venv/Scripts/python eval/import_feedback.py [--rating down] [--limit 100] [--out eval/feedback_candidates.jsonl]

读真实库（memory/chat_history.db），只读会话数据不写；输出文件默认不覆盖 golden_set.jsonl。
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.memory import Memory  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_set.jsonl"


def load_golden_questions() -> set[str]:
    """golden set 已有问题集合（问题原文精确匹配判重）"""
    if not GOLDEN.exists():
        return set()
    return {
        json.loads(line)["question"]
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def to_candidate(row: dict, golden_questions: set[str]) -> dict:
    """一行反馈样本 → golden set 字段兼容的候选记录（待人工补全的字段留空）"""
    return {
        "question": row["question"],
        "expected_docs": [],
        "answer_points": [],
        "category": "from_feedback",
        "difficulty": "medium",
        "answer": row["answer"],
        "already_in_golden": row["question"] in golden_questions,
        "feedback": {
            "rating": row["rating"],
            "session_id": row["session_id"],
            "message_id": row["message_id"],
            "question_id": row["question_id"],
            "rated_at": row["updated_at"],
        },
    }


def main():
    ap = argparse.ArgumentParser(description="导出消息反馈样本为 golden set 候选")
    ap.add_argument("--rating", choices=("down", "up"), default="down",
                    help="导出点踩（默认）或点赞样本")
    ap.add_argument("--limit", type=int, default=100, help="最多导出条数（按反馈时间倒序）")
    ap.add_argument("--out", default=str(ROOT / "eval" / "feedback_candidates.jsonl"),
                    help="输出 JSONL 路径")
    args = ap.parse_args()

    rows = Memory().get_feedback_samples(rating=args.rating, limit=args.limit)
    # 无前置提问的回答（如会话历史被截断）对出题无意义，跳过并单独报告
    skipped = sum(1 for r in rows if not r["question"])
    rows = [r for r in rows if r["question"]]

    golden_questions = load_golden_questions()
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_candidate(row, golden_questions), ensure_ascii=False) + "\n")

    dup = sum(1 for r in rows if r["question"] in golden_questions)
    print(f"导出 {len(rows)} 条 {args.rating} 样本 → {out}"
          + (f"（另有 {skipped} 条无前置提问已跳过）" if skipped else ""))
    if rows:
        print(f"其中 {dup} 条与 golden_set.jsonl 问题重复（already_in_golden=true）")
        print("提示：候选不是成品 golden 样本，expected_docs / answer_points / category / difficulty"
              " 需人工补全归类后再并入 golden_set.jsonl")


if __name__ == "__main__":
    main()
