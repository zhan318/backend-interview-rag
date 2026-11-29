"""测试工具注册表：注册、schema 生成、调用"""

from tools import registry


def test_registry_contains_expected_tools():
    names = set(registry.tools.keys())
    # 核心工具都应存在（数量会随功能增长，只断言必要的存在）
    for expected in (
        "calculate",
        "get_weather",
        "get_hotlist",
        "search_obsidian_notes",
        "read_obsidian_note",
        "mock_interview",
        "knowledge_search",
        "web_search",
    ):
        assert expected in names, f"缺少工具 {expected}"


def test_registry_generates_schemas():
    # schema 数量应与工具数量一致
    assert len(registry.schemas) == len(registry.tools)
    for schema in registry.schemas:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "parameters" in schema["function"]


def test_calculator_invocation():
    assert "2" in registry.tools["calculate"]("1+1")


def test_schema_has_parameters_properties():
    # 每个 schema 的 parameters 都应包含 properties 字段
    for schema in registry.schemas:
        assert "properties" in schema["function"]["parameters"]


# ═══════════════════════════════════════════
#  联网工具的故障话术契约：失败不得伪装成「空结果」
#  （伪装成空结果会诱导 LLM 换关键词重试，烧光 ReAct 全部轮次）
# ═══════════════════════════════════════════


def test_web_search_flags_anomaly_page_not_no_results():
    """DDG 风控页（HTTP 200 但无结果结构）不得报「没有找到相关结果」诱导换词重试"""
    from tools.web_search import _empty_result_message

    assert "请勿再重试" in _empty_result_message("<html>anomaly</html>")
    # 页面确有结果结构、只是被过滤光，才是真正的「无结果」
    assert "换个关键词" in _empty_result_message('<a class="result__a" href="u">t</a>')


def test_web_search_failure_tells_llm_to_stop(monkeypatch):
    """连接失败/超时的话术必须包含「请勿再重试」，防止同一轮回答里反复调用"""
    import httpx

    from tools import web_search as ws

    monkeypatch.setattr(ws, "_MIN_INTERVAL", 0)  # 跳过节流，避免测试空等

    def raise_timeout(*args, **kwargs):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(ws.httpx, "Client", raise_timeout)
    assert "请勿再重试" in ws.web_search("AI 新闻")


def test_hotlist_failure_not_masked_as_empty(monkeypatch):
    """接口故障必须带原因并停止重试，不能伪装成「热榜暂时没有数据」"""
    from tools import hotlist as hl

    def boom(url):
        raise RuntimeError("请求超时（网络不可达或被墙）")

    monkeypatch.setattr(hl, "_fetch_json", boom)
    out = hl.get_hotlist("github")
    assert "失败" in out
    assert "请勿再重试" in out
