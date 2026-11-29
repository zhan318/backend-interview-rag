"""模拟面试工具 —— 从 Obsidian 疑难总结中提取问题，供 Agent 进行模拟面试

题库优先：主题命中笔记「疑难总结」则用笔记题库；
主题不在题库时由 LLM 现场生成题目兜底（缓存复用，标注「模型生成」），
LLM 生成失败才退回「列出可选题」。
"""

import re
from pathlib import Path

from tools import registry
from utils.logger import get_logger

logger = get_logger(__name__)

# LLM 兜底生成的题目缓存：{主题关键词小写: [题目, ...]}
# 同一主题的多轮出题（答后点评→自动出下一题）复用同一份生成结果
_generated_cache: dict[str, list[str]] = {}
# 与前端考试 UI 的「第 x / 10 题」长度对齐
GENERATED_QUESTION_COUNT = 10


def _get_quiz_summary_dir() -> Path | None:
    """获取疑难总结目录路径（模糊匹配：目录名包含「疑难总结」即可，兼容改名）"""
    from config import OBSIDIAN_VAULT_DIR

    if not OBSIDIAN_VAULT_DIR:
        return None
    vault = Path(OBSIDIAN_VAULT_DIR)
    ai_dir = vault / "AI学习"
    if not ai_dir.is_dir():
        return None
    for d in sorted(ai_dir.iterdir()):
        if d.is_dir() and "疑难总结" in d.name:
            return d
    return None


def _parse_questions(content: str) -> list[dict]:
    """从 Markdown 内容中提取问题，按主题分组。

    返回: [{"topic": "Python 对象与 is 运算符", "questions": ["问题1", ...]}, ...]
    """
    topics = []
    current_topic = ""
    current_questions: list[str] = []

    lines = content.split("\n")
    for line in lines:
        stripped = line.strip()
        # 匹配 ## 或 # 标题作为主题，以及「主题：xxx」格式的行
        is_topic = (
            (stripped.startswith("## ") or stripped.startswith("# "))
            and not stripped.startswith("### ")
        ) or stripped.startswith("主题：")

        if is_topic:
            if current_topic and current_questions:
                topics.append({
                    "topic": current_topic,
                    "questions": current_questions,
                })
            # 去掉 # 号和空格
            current_topic = stripped.lstrip("#").strip()
            current_questions = []
        # 匹配 - 开头的列表项作为问题（支持中英文问号）
        elif line.strip().startswith("- ") and ("?" in line or "？" in line):
            q = line.strip()[2:].strip()
            if len(q) > 10:  # 过滤太短的
                current_questions.append(q)

    # 最后一个 topic
    if current_topic and current_questions:
        topics.append({
            "topic": current_topic,
            "questions": current_questions,
        })

    return topics


@registry.register(
    description=(
        "【面试模式主入口】开始/继续一场模拟面试。"
        "调用本工具就等于立刻出题，topic 是用户给的面试方向（可为空，按笔记库自动选题）。"
        "当用户说「模拟面试」「考考我」或进入面试模式输入主题时立即调用。"
    )
)
def mock_interview(topic: str = "", index: int = 0) -> str:
    """从疑难总结中获取面试问题。

    Args:
        topic: 面试主题关键词，如 "Python"、"并发"、"RAG"、"对象模型"、"排序" 等。
               空字符串表示返回所有主题。支持模糊匹配。
        index: 题号索引（0 = 第 1 题），用于"一题一答"模式。
               大于题库长度时返回"题库已答完"提示。

    兜底规则：主题不在题库（含 vault 未配置/为空）时，由 LLM 现场生成
    GENERATED_QUESTION_COUNT 道题并缓存（同一主题后续 index 复用，不再重复调用 LLM），
    题目标注「模型生成」；LLM 不可用时退回「列出可选题」。

    Returns:
        index == 0 且 topic 为空：格式化所有主题的题目列表（兼容旧调用）
        index > 0 或单题模式：返回单题
    """
    quiz_dir = _get_quiz_summary_dir()
    md_files: list[Path] = []
    if quiz_dir is not None:
        # 读取所有 .md 文件（排除时间线）
        md_files = sorted(
            [f for f in quiz_dir.glob("*.md") if f.name != "时间线.md"],
            reverse=True,  # 最新的在前
        )

    all_topics: list[dict] = []
    for f in md_files:
        try:
            content = f.read_text(encoding="utf-8")
            all_topics.extend(_parse_questions(content))
        except Exception as e:
            logger.warning("读取 %s 失败: %s", f.name, e)

    # 按主题筛选；题库没有该主题（或 vault 未配置/为空）时走 LLM 兜底
    if topic:
        keyword = topic.lower()
        matched = [t for t in all_topics if keyword in t["topic"].lower()]
        if matched:
            all_topics = matched
        else:
            # 兜底：LLM 现场生成题目（缓存复用），生成失败才退回「列出可选题」
            generated = _generate_questions_via_llm(topic)
            if generated:
                label = f"{topic}（模型生成）"
                flat = [{"topic": label, "question": q} for q in generated]
                if index < len(flat):
                    item = flat[index]
                    provenance = (
                        "\n\n> ℹ️ 该主题不在你的笔记题库中，本题由模型生成，非来自你的笔记。"
                        if index == 0 else ""
                    )
                    return (
                        f"## 面试题（第 {index + 1} 题 / 共 {len(flat)} 题）\n\n"
                        f"**主题**：{label}\n\n"
                        f"**问题**：{item['question']}"
                        f"{provenance}"
                    )
                return (
                    f"本主题的 {len(flat)} 道题已答完。"
                    f"可以换个主题继续，或回到笔记题库里的主题：\n{_list_all_topics(md_files)}"
                )
            available = _list_all_topics(md_files)
            return (
                f"未找到与「{topic}」相关的主题，且模型出题不可用。\n"
                f"疑难总结中的主题有：\n{available}"
            )

    if not all_topics:
        # 无主题参数时的历史报错信息（保持原样）
        if quiz_dir is None:
            return "未找到疑难总结目录（请确认 Obsidian vault 中有 AI学习/疑难总结/ 文件夹）。"
        if not md_files:
            return "疑难总结目录中暂无笔记。"
        return "未能从疑难总结中提取到问题。"

    # 扁平化所有问题（按主题顺序），用于按 index 单题取出
    flat: list[dict] = []  # [{"topic": str, "question": str}, ...]
    for t in all_topics:
        for q in t["questions"]:
            flat.append({"topic": t["topic"], "question": q})

    # 单题模式（Agent 兜底走这条）
    if 0 <= index < len(flat):
        item = flat[index]
        return (
            f"## 面试题（第 {index + 1} 题 / 共 {len(flat)} 题）\n\n"
            f"**主题**：{item['topic']}\n\n"
            f"**问题**：{item['question']}"
        )
    if index >= len(flat) and flat:
        return f"题库已答完（共 {len(flat)} 题）。你可以换个主题或说「重新开始」。"

    # 格式化输出
    lines = ["# 🎯 模拟面试问题\n"]
    total = 0
    for t in all_topics:
        lines.append(f"## {t['topic']}")
        for j, q in enumerate(t["questions"], 1):
            lines.append(f"{j}. {q}")
            total += 1
        lines.append("")  # 主题间空行

    lines.append(f"---\n共 {len(all_topics)} 个主题，{total} 道题")
    return "\n".join(lines)


def _list_all_topics(md_files: list[Path]) -> str:
    """列出所有疑难总结中的主题"""
    topics = set()
    for f in md_files:
        try:
            content = f.read_text(encoding="utf-8")
            for line in content.split("\n"):
                if line.startswith("## ") and not line.startswith("### "):
                    topics.add(line[3:].strip())
        except Exception:
            pass
    return "\n".join(f"- {t}" for t in sorted(topics)) if topics else "（暂无）"


def _parse_numbered_questions(text: str) -> list[str]:
    """从 LLM 输出中解析编号题目行（要求每行一道、带问号）"""
    questions = []
    for line in text.split("\n"):
        s = line.strip()
        if not ("？" in s or "?" in s):
            continue
        m = re.match(r"^\d+\s*[.、)）]?\s*(.{10,})$", s)
        if m:
            q = m.group(1).strip()
            if q not in questions:
                questions.append(q)
    return questions


def _generate_questions_via_llm(topic: str) -> list[str] | None:
    """题库没有该主题时，用 LLM 现场生成面试题（结果缓存复用）。

    失败（无 Key / 超时 / 解析不出）返回 None，由调用方退回「列出可选题」。
    """
    cached = _generated_cache.get(topic.lower())
    if cached:
        return cached
    try:
        from chatbot.chatbot import chat

        prompt = (
            f"你是资深后端技术面试官。请针对主题「{topic}」出 {GENERATED_QUESTION_COUNT} 道面试题。\n"
            "要求：\n"
            f"- 恰好 {GENERATED_QUESTION_COUNT} 道题，每行一道，以 1. 2. 3. 编号开头\n"
            "- 每道题以问号结尾，只输出题目本身，不要开场白、不要解析答案\n"
            "- 难度由浅入深，覆盖概念、实践与常见陷阱\n"
            "- 用中文出题"
        )
        resp = chat([{"role": "user", "content": prompt}])
        text = resp.choices[0].message.content or ""
        questions = _parse_numbered_questions(text)
        if not questions:
            logger.warning("LLM 兜底出题解析为空（topic=%s）", topic)
            return None
        questions = questions[:GENERATED_QUESTION_COUNT]
        _generated_cache[topic.lower()] = questions
        logger.info("LLM 兜底出题成功（topic=%s, %d 题）", topic, len(questions))
        return questions
    except Exception as e:
        logger.warning("LLM 兜底出题失败（topic=%s）: %s", topic, e)
        return None
