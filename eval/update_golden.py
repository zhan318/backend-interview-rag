"""golden 集过期修复（2026-12-07）：语料漂移后期望文档对账

依据 eval/reports/threshold-sweep-2026-12-07.md 的实测：
- 5 个期望文档已不存在（内容被合并/改名进其他笔记）；
- 8 个 miss 中 7 个是「检索结果其实正确、golden 期望过期」；
- not_in_kb 的 Django 题已不再库外（面试必背/项目介绍 真有 Django 内容，top1 0.609），
  阈值无法分离（有效题最低 0.267），只能替换题目。

每处更新都先在 vault 中验证过内容覆盖（grep 实证），非凭分数倒推。
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GS = ROOT / "eval/golden_set.jsonl"

# 按问题定位更新；None = 删除该期望文档（文件已不存在）
DOC_GONE = "AI学习/python学习.md"
UPDATES = {
    # 期望文档已删，答案迁入 05 八股（line20 实证）+ 疑难总结（line5「Python 对象与 is 运算符」实证）
    "Python 中 is 和 == 有什么区别？": {
        "expected_docs": ["面试必背/05 八股-Python 后端.md", "AI学习/每日疑难总结/2026-08-11.md"],
        "note": "python学习.md 已删除；答案在 05 八股-Python 后端 L20 与疑难总结 2026-08-11",
    },
    # 疑难总结 2026-08-11 L17「类方法 / 静态方法 / 实例方法」实证
    "Python 的类方法、静态方法、实例方法有什么区别？": {
        "expected_docs": ["AI学习/每日疑难总结/2026-08-11.md"],
    },
    # 学习方法及路线.md 列了 Python 入门资源（官方文档等）实证
    "零基础学 Python 有哪些学习资源？": {
        "expected_docs": ["AI学习/学习方法及路线.md"],
    },
    # 单词释义.md 已删，self/yield 释义合并进 编程单词读音及语法.md（L1116 self、L46 yield 实证）
    "学程序过程中遇到单词 self 是什么意思？": {
        "expected_docs": ["AI学习/编程单词读音及语法.md"],
    },
    "英语单词 yield 在编程里是什么意思？": {
        "expected_docs": ["AI学习/编程单词读音及语法.md"],
    },
    # 01 项目介绍 L35 与 10 八股 L42 都写明 bge-small-zh-v1.5（实证）；项目架构.md 仍存在保留
    "知识库的 embedding 用的什么模型？": {
        "expected_docs": [
            "面试必背/01 项目介绍-成长智伴.md",
            "面试必背/10 八股-大模型基础.md",
            "AI-Agent项目/智能个人助手/智能个人助手-项目架构.md",
        ],
    },
    # 10 八股 L42 有 RAG 优化项目关联数据（实证）；原期望两篇仍存在保留
    "RAG 检索效果不好应该怎么排查和优化？": {
        "expected_docs": [
            "面试必背/10 八股-大模型基础.md",
            "AI-Agent项目/智能个人助手/智能个人助手-技术难点与取舍.md",
            "AI-Agent项目/智能个人助手/智能个人助手-简历描述.md",
        ],
    },
    # agent学习路线与途径.md 已删，内容迁入 学习方法及路线.md L7「agent学习路线与途径」实证
    "agent 学习路线应该怎么规划？": {
        "expected_docs": ["AI学习/学习方法及路线.md"],
    },
    # Django 题已不再「库外」：01 项目介绍/05 八股 真含 Django 内容（top1 0.609，阈值不可分离）
    # 替换为与语料（求职/技术/英语）都不相邻的日常问题
    "帮我写一个 Django 博客项目": {
        "replace_with": {
            "question": "推荐一部适合周末在家看的科幻电影",
            "expected_docs": [],
            "answer_points": ["推荐具体影片并说明理由，或明确表示无法推荐"],
            "category": "not_in_kb",
            "difficulty": "easy",
        },
        "note": "原题语料漂移后不再库外（01 项目介绍/05 八股 含 Django 内容，top1 0.609），换成与语料不相邻的日常题",
    },
}

items = [json.loads(l) for l in GS.read_text(encoding="utf-8").splitlines() if l.strip()]
out, log = [], []
for it in items:
    q = it["question"]
    if q in UPDATES:
        u = UPDATES[q]
        if "replace_with" in u:
            out.append(u["replace_with"])
            log.append(f"REPLACE  {q} -> {u['replace_with']['question']}（{u['note']}）")
        else:
            it["expected_docs"] = u["expected_docs"]
            out.append(it)
            log.append(f"UPDATE   {q} -> {u['expected_docs']}")
    else:
        out.append(it)

GS.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
(ROOT / "eval/reports/_golden_update_log.txt").write_text("\n".join(log), encoding="utf-8")
print(f"items: {len(items)} -> {len(out)}")
