"""测试 Agent：工具调度（_execute_tool）与上下文加载（_load_context）"""

from types import SimpleNamespace

import pytest

from agent import agent as agent_mod


class FakeVectorMemory:
    """替代 chromadb 向量记忆，测试用空实现"""

    def search(self, *args, **kwargs):
        return []

    def add_turn(self, *args, **kwargs):
        pass

    def clear_session(self, *args, **kwargs):
        pass


@pytest.fixture
def patched_agent(monkeypatch, memory):
    """构造一个使用隔离数据库 + 假向量记忆的 Agent"""
    monkeypatch.setattr(agent_mod, "Memory", lambda: memory)
    monkeypatch.setattr(agent_mod, "get_vector_memory", lambda: FakeVectorMemory())
    return agent_mod.Agent(session_id="test_session")


def _tool_call(name, arguments):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def test_execute_tool_calculator(patched_agent):
    result = patched_agent._execute_tool(
        _tool_call("calculate", '{"expression": "1+1"}')
    )
    assert "2" in result


def test_execute_tool_unknown(patched_agent):
    result = patched_agent._execute_tool(_tool_call("no_such_tool", "{}"))
    assert "不存在" in result


def test_execute_tool_bad_json(patched_agent):
    result = patched_agent._execute_tool(_tool_call("calculate", "not-json"))
    assert "参数解析失败" in result


def test_execute_tool_missing_arg(patched_agent):
    # calculate 需要 expression 参数，缺参应报错（被捕获，不抛异常）
    result = patched_agent._execute_tool(_tool_call("calculate", "{}"))
    assert "失败" in result or "错误" in result


def test_load_context_injects_summary(patched_agent, memory):
    # 预置：一条旧摘要 + 3 条历史消息
    memory.save_session_summary("test_session", "用户之前学过 Python 并发", 10)
    memory.save_message("test_session", "user", "第一条")
    memory.save_message("test_session", "assistant", "回复一")
    memory.save_message("test_session", "user", "第二条")

    patched_agent._load_context()

    # 上下文里应包含摘要 system 消息 + 最近历史
    contents = [m["content"] for m in patched_agent.messages]
    assert any("用户之前学过 Python 并发" in c for c in contents)
    assert any(c == "第一条" for c in contents)
    assert any(c == "回复一" for c in contents)
    # 第一条仍是 system prompt
    assert patched_agent.messages[0]["role"] == "system"


# ── 引用合法性（评估 4.7） ──

_PASSAGES = "[1] 来源: a.md\n片段一\n\n[2] 来源: b.md\n片段二"


def test_run_sanitizes_fabricated_citations(patched_agent, monkeypatch):
    """检索后编造编号（[3] 超出 2 条片段）在出口被清洗；合法 [1] 保留"""
    calls = {"n": 0}

    def fake_chat(messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            tc = SimpleNamespace(id="t1", function=SimpleNamespace(
                name="search_obsidian_notes", arguments='{"query": "x"}'))
            msg = SimpleNamespace(content="", tool_calls=[tc])
            msg.model_dump = lambda: {"role": "assistant", "content": ""}
            return SimpleNamespace(choices=[SimpleNamespace(
                message=msg,
                finish_reason="tool_calls")], usage=None)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="答案引用 [3]（编造）和 [1]（合法）", tool_calls=[]),
            finish_reason="stop")], usage=None)

    monkeypatch.setattr(agent_mod, "chat", fake_chat)
    # 工具结果打桩：绕开真实检索（此处只验证出口清洗的接线）
    monkeypatch.setattr(patched_agent, "_execute_tool", lambda tc: _PASSAGES)

    answer = patched_agent.run("问")
    assert "[3]" not in answer
    assert "[1]" in answer


def test_run_without_tool_results_keeps_brackets(patched_agent, monkeypatch):
    """纯聊天（无检索片段）：方括号内容是普通文本，不得清洗"""
    def fake_chat(messages, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="数组下标 arr[9] 从 0 开始", tool_calls=[]),
            finish_reason="stop")], usage=None)

    monkeypatch.setattr(agent_mod, "chat", fake_chat)
    assert patched_agent.run("问") == "数组下标 arr[9] 从 0 开始"


def test_load_context_without_summary(patched_agent, memory):
    memory.save_message("test_session", "user", "hi")
    patched_agent._load_context()
    # 没有摘要时不报错，且消息正常
    assert patched_agent.messages[0]["role"] == "system"
    assert any(m["content"] == "hi" for m in patched_agent.messages)


def test_clear_memory(patched_agent, memory):
    memory.save_message("test_session", "user", "hi")
    patched_agent.clear_memory()
    assert memory.count_messages("test_session") == 0
    assert memory.get_session_summary("test_session") is None
    assert len(patched_agent.messages) == 1  # 只剩 system prompt


class _StreamChunk:
    """模拟 openai 流式 chunk：被测代码只访问 choices[0].delta.content"""

    def __init__(self, delta: str):
        self.choices = [SimpleNamespace(delta=SimpleNamespace(content=delta))]


def test_run_stream_streams_incrementally(patched_agent, monkeypatch):
    """同步流式通道必须真正流式（collected 先初始化再累加）。

    回归背景：_run_stream_impl 曾在未初始化 collected 的情况下直接累加，
    NameError 被下方 except 吞掉后静默回退非流式重试——表现为 chat 被调用
    两次、token 事件一次性整段吐出。此用例锁死「流式成功时不触发回退」。
    """
    calls = {"chat": 0, "stream": 0}

    def fake_chat(messages, **kwargs):
        calls["chat"] += 1
        msg = SimpleNamespace(content="", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    def fake_chat_stream(messages, **kwargs):
        calls["stream"] += 1
        return iter([_StreamChunk("第一段。"), _StreamChunk("第二段。")])

    monkeypatch.setattr(agent_mod, "chat", fake_chat)
    monkeypatch.setattr(agent_mod, "chat_stream", fake_chat_stream)

    events = list(patched_agent.run_stream("讲一下"))

    assert [e["type"] for e in events] == ["token", "token", "done"]  # 每个 chunk 一个 token
    assert events[0]["content"] == "第一段。"
    assert events[-1]["content"] == "第一段。第二段。"
    # 流式成功不允许走非流式回退：chat 只允许出现 1 次（第 1 轮的工具决策调用）
    assert calls == {"chat": 1, "stream": 1}


def test_run_records_token_usage(patched_agent, monkeypatch):
    """run() 应把响应 usage 累计落库（CLI 直调无 user_id 也计入，按 NULL 归组）"""
    def fake_chat(messages, **kwargs):
        msg = SimpleNamespace(content="答案", tool_calls=[])
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, model="deepseek-chat")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)

    monkeypatch.setattr(agent_mod, "chat", fake_chat)
    patched_agent.run("你好")

    stats = patched_agent.memory.get_llm_usage_stats(user_id=None)
    assert stats["total_tokens"] == 15
    assert stats["llm_calls"] == 1


def test_run_stream_records_usage_and_skips_usage_only_chunk(patched_agent, monkeypatch):
    """流式收尾的 usage-only chunk（choices 为空）不得让循环崩溃，其用量要被累计"""
    def fake_chat(messages, **kwargs):
        msg = SimpleNamespace(content="", tool_calls=[])
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, model="m")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)

    def fake_chat_stream(messages, **kwargs):
        yield _StreamChunk("第一段。")
        # 形态一（DeepSeek/GLM 实测）：usage 附在带 choices 的收尾 chunk 上
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=""), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=7, total_tokens=27, model="deepseek-chat"),
        )
        # 形态二（OpenAI 规范）：独立 usage-only chunk，choices 为空
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3, model="deepseek-chat"),
        )

    monkeypatch.setattr(agent_mod, "chat", fake_chat)
    monkeypatch.setattr(agent_mod, "chat_stream", fake_chat_stream)

    events = list(patched_agent.run_stream("讲一下", user_id=1))

    assert [e["type"] for e in events] == ["token", "done"]  # 两种收尾 chunk 都不产生 token 事件
    stats = patched_agent.memory.get_llm_usage_stats(user_id=1)
    assert stats["total_tokens"] == 45  # 决策轮 15 + 27 + 3
    assert stats["llm_calls"] == 3
