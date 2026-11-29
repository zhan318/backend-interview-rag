"""引用角标合法性校验（评估报告 4.7：生成层可信约束）

问题：LLM 可能编造超出检索集范围的引用编号——本轮只有 3 条片段却标注 [7]，
前端 decorateCitations 会把它渲染成指向虚无的徽章，用户点过去无原文可回溯，
审计链路断掉。

解法：出口处统一清洗。只删越界角标本身，不动正文——编造的编号没有信息价值，
但正文可能是对的；合法角标（含 [1][2] 连续标注）原样保留。

口径对齐：
- 角标正则与前端 markdown.tsx decorateCitations 完全一致（[1-3 位数字]）；
- 「片段上限」来自本轮工具返回的「[n] 来源:」头行（knowledge/passages.format_passages
  的固定格式），两条检索工具（obsidian / knowledge）同源。
"""

import re

from utils.logger import get_logger
from utils.metrics import CITATION_DROPPED_TOTAL

logger = get_logger(__name__)

# 纯数字角标（与前端 decorateCitations 同口径）；限 1-3 位，防误伤 [json][0] 之类的长内容
_CITATION_RE = re.compile(r"\[(\d{1,3})\]")
# 检索工具返回片段的头行：[1] 来源: 路径
_PASSAGE_HEADER_RE = re.compile(r"^\[(\d{1,3})\] 来源:", re.MULTILINE)


def max_passage_index(tool_results: str | list[str]) -> int:
    """从本轮工具返回文本中取片段编号上限；没有片段头行返回 0。

    多次检索时片段各自从 1 编号，取最大值兜底（模型可能引用任意一次的结果）。
    """
    if isinstance(tool_results, str):
        tool_results = [tool_results]
    cap = 0
    for text in tool_results:
        for m in _PASSAGE_HEADER_RE.finditer(text or ""):
            cap = max(cap, int(m.group(1)))
    return cap


def sanitize_citations(text: str, max_index: int) -> str:
    """移除超出 [1, max_index] 范围的引用角标，合法角标原样保留。

    max_index <= 0 时原样返回：本轮没有检索片段，文本里的 [n] 可能只是普通
    方括号内容（如数组下标 arr[5]、JSON 路径），一律不动。
    """
    if max_index <= 0 or not text:
        return text

    dropped = 0

    def _repl(m: re.Match) -> str:
        nonlocal dropped
        if 1 <= int(m.group(1)) <= max_index:
            return m.group(0)
        dropped += 1
        return ""

    out = _CITATION_RE.sub(_repl, text)
    if dropped:
        logger.info("清洗越界引用角标 %d 个（片段上限 %d）", dropped, max_index)
        CITATION_DROPPED_TOTAL.inc(dropped)
    return out
