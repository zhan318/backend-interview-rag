"""引用角标合法性校验（评估 4.7）：编造编号清洗 + 片段上限解析"""

from utils.citations import max_passage_index, sanitize_citations

# ── sanitize_citations ──

def test_keeps_in_range_drops_out_of_range():
    assert sanitize_citations("希尔排序 [4]，快排 [1][2]。", 3) == "希尔排序 ，快排 [1][2]。"


def test_zero_cap_leaves_text_untouched():
    """本轮无检索片段：普通方括号内容（数组下标等）不得误伤"""
    text = "数组 arr[5] 的下标 [0] 从零开始"
    assert sanitize_citations(text, 0) == text


def test_badge_at_boundary_kept():
    assert sanitize_citations("恰好压线 [3] 与越界 [4]", 3) == "恰好压线 [3] 与越界 "


def test_three_digit_badges():
    assert sanitize_citations("[999]", 3) == ""
    assert sanitize_citations("[100]", 100) == "[100]"


def test_empty_text_safe():
    assert sanitize_citations("", 3) == ""


# ── max_passage_index ──

def test_max_passage_index_from_tool_results():
    t1 = "[1] 来源: a.md\n正文一\n\n[2] 来源: b.md\n正文二"
    t2 = "[1] 来源: c.md\n正文三"
    assert max_passage_index([t1, t2]) == 2
    assert max_passage_index(t2) == 1


def test_max_passage_index_empty():
    assert max_passage_index([]) == 0
    assert max_passage_index("") == 0
    # 普通工具输出（weather / calculator 等）没有片段头行，不该给出上限
    assert max_passage_index(["北京今天晴，25 度"]) == 0
