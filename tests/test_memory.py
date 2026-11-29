"""测试 Memory 层：用户认证 + 会话摘要（上下文压缩的存储部分）"""

import pytest

# ── 认证 ──

def test_register_returns_token(memory):
    ok, token = memory.register_user("alice", "alice@test.com", "secret123")
    assert ok is True
    assert token  # 非空 token


def test_register_duplicate_username(memory):
    memory.register_user("alice", "alice@test.com", "secret123")
    ok, msg = memory.register_user("alice", "other@test.com", "secret123")
    assert ok is False
    assert "用户名" in msg


def test_register_duplicate_email(memory):
    memory.register_user("alice", "alice@test.com", "secret123")
    ok, msg = memory.register_user("bob", "alice@test.com", "secret123")
    assert ok is False
    assert "邮箱" in msg


def test_login_success_and_wrong_password(memory):
    memory.register_user("alice", "alice@test.com", "secret123")
    ok, token = memory.login_user("alice", "secret123")
    assert ok is True
    assert token
    ok, msg = memory.login_user("alice", "wrong")
    assert ok is False


def test_login_by_email(memory):
    memory.register_user("alice", "alice@test.com", "secret123")
    ok, _ = memory.login_user("alice@test.com", "secret123")
    assert ok is True


def test_verify_token_roundtrip(memory):
    _, token = memory.register_user("alice", "alice@test.com", "secret123")
    uid = memory.verify_token(token)
    assert uid is not None
    assert uid > 0


def test_verify_invalid_token(memory):
    assert memory.verify_token("") is None
    assert memory.verify_token("nonexistent-token") is None


def test_update_password(memory):
    _, token = memory.register_user("alice", "alice@test.com", "oldpass123")
    uid = memory.verify_token(token)
    # 旧密码错误 → 拒绝
    ok, msg = memory.update_password(uid, "wrongpass", "newpass123")
    assert ok is False
    # 旧密码正确 → 成功
    ok, msg = memory.update_password(uid, "oldpass123", "newpass123")
    assert ok is True
    # 用新密码登录
    ok, _ = memory.login_user("alice", "newpass123")
    assert ok is True


def test_revoke_token(memory):
    _, token = memory.register_user("alice", "alice@test.com", "secret123")
    memory.revoke_token(token)
    assert memory.verify_token(token) is None


# ── 会话摘要（上下文压缩存储） ──

def test_summary_save_and_get(memory):
    assert memory.get_session_summary("s1") is None
    memory.save_session_summary("s1", "用户在学 Python", 10)
    s = memory.get_session_summary("s1")
    assert s["summary"] == "用户在学 Python"
    assert s["compressed_until_id"] == 10


def test_summary_upsert(memory):
    memory.save_session_summary("s1", "旧摘要", 10)
    memory.save_session_summary("s1", "新摘要", 20)
    s = memory.get_session_summary("s1")
    assert s["summary"] == "新摘要"
    assert s["compressed_until_id"] == 20


def test_count_messages(memory):
    assert memory.count_messages("s1") == 0
    memory.save_message("s1", "user", "hi")
    memory.save_message("s1", "assistant", "hello")
    assert memory.count_messages("s1") == 2


def test_get_messages_range(memory):
    for i in range(5):
        memory.save_message("s1", "user" if i % 2 == 0 else "assistant", f"m{i}")
    msgs = memory.get_messages_range("s1", after_id=0)
    assert len(msgs) == 5
    # 升序，含 id
    assert msgs[0]["id"] == 1
    assert msgs[-1]["id"] == 5
    # after_id 过滤
    msgs2 = memory.get_messages_range("s1", after_id=2)
    assert len(msgs2) == 3
    assert msgs2[0]["id"] == 3


def test_clear_session_removes_summary(memory):
    memory.save_message("s1", "user", "hi")
    memory.save_session_summary("s1", "摘要", 1)
    memory.clear_session("s1")
    assert memory.get_session_summary("s1") is None
    assert memory.count_messages("s1") == 0


def test_delete_session_removes_summary(memory):
    memory.register_user("alice", "alice@test.com", "secret123")
    memory.save_session_summary("s1", "摘要", 1)
    memory.delete_session("s1")
    assert memory.get_session_summary("s1") is None


# ── 消息反馈（点赞/点踩） ──

def test_message_feedback_upsert_and_validate(memory):
    memory.save_message("s1", "assistant", "回答内容")
    with memory._connect() as conn:
        mid = conn.execute("SELECT MAX(id) FROM conversations").fetchone()[0]

    assert memory.save_message_feedback(1, "s1", mid, "up") is True
    assert memory.get_feedback_by_session("s1") == {mid: "up"}

    # 重复提交视为改评（upsert）
    assert memory.save_message_feedback(1, "s1", mid, "down") is True
    assert memory.get_feedback_by_session("s1") == {mid: "down"}

    # 非法评分 / 消息不属于该会话 / user 消息一律拒绝
    assert memory.save_message_feedback(1, "s1", mid, "meh") is False
    assert memory.save_message_feedback(1, "s2", mid, "up") is False


def test_message_feedback_rejects_user_role(memory):
    """只允许给 assistant 消息评分（用户自己的话没有评价意义）"""
    memory.save_message("s1", "user", "我的提问")
    with memory._connect() as conn:
        mid = conn.execute("SELECT MAX(id) FROM conversations").fetchone()[0]
    assert memory.save_message_feedback(1, "s1", mid, "up") is False


# ── LLM token 用量 ──

def test_llm_usage_stats_aggregate_per_user(memory):
    memory.save_llm_usage("s1", "deepseek", "deepseek-chat", 10, 5, user_id=1)
    memory.save_llm_usage("s1", "glm", "glm-4.5-air", 20, 8, user_id=1)
    memory.save_llm_usage("s2", "glm", "glm-4.5-air", 100, 50, user_id=2)  # 其他用户不计入

    stats = memory.get_llm_usage_stats(user_id=1)
    assert stats["prompt_tokens"] == 30
    assert stats["completion_tokens"] == 13
    assert stats["total_tokens"] == 43
    assert stats["llm_calls"] == 2
    assert stats["today_tokens"] == 43  # 刚插入的记录都算今天


def test_llm_usage_stats_includes_null_user(memory):
    """CLI 直调（无 user_id）的记录用 None 查询可见（IS 匹配 NULL）"""
    memory.save_llm_usage("cli", "deepseek", "deepseek-chat", 7, 3, user_id=None)
    stats = memory.get_llm_usage_stats(user_id=None)
    assert stats["total_tokens"] == 10
    assert stats["llm_calls"] == 1


def test_llm_usage_by_model_groups_and_sorts(memory):
    memory.save_llm_usage("s1", "deepseek", "deepseek-chat", 10, 5, user_id=1)
    memory.save_llm_usage("s1", "deepseek", "deepseek-chat", 1, 1, user_id=1)  # 同模型合并
    memory.save_llm_usage("s1", "glm", "glm-4.5-air", 100, 50, user_id=1)
    memory.save_llm_usage("s2", "glm", "glm-4.5-air", 999, 999, user_id=2)  # 其他用户不计入

    rows = memory.get_llm_usage_by_model(user_id=1)
    # 消耗降序
    assert [(r["provider"], r["model"]) for r in rows] == [("glm", "glm-4.5-air"), ("deepseek", "deepseek-chat")]
    glm, ds = rows
    assert (glm["total_tokens"], glm["calls"]) == (150, 1)
    assert (ds["prompt_tokens"], ds["completion_tokens"]) == (11, 6)
    assert memory.get_llm_usage_by_model(user_id=None) == []  # IS 匹配：NULL 用户单独归组


def test_llm_usage_daily_groups_by_localtime_day(memory):
    with memory._connect() as conn:
        conn.execute(
            "INSERT INTO llm_usage (user_id, session_id, total_tokens, calls, created_at)"
            " VALUES (1, 's1', 100, 2, datetime('now', 'localtime', '-2 days'))"
        )
        conn.execute(
            "INSERT INTO llm_usage (user_id, session_id, total_tokens, calls, created_at)"
            " VALUES (1, 's1', 50, 1, datetime('now', 'localtime', '-9 days'))"  # 超出 7 天窗口
        )
    memory.save_llm_usage("s1", "deepseek", "deepseek-chat", 7, 3, user_id=1)  # 今天

    rows = memory.get_llm_usage_daily(user_id=1, days=7)
    assert len(rows) == 2  # 无消耗的日期不占位，-9 天的记录被窗口过滤
    assert rows[0]["day"] < rows[-1]["day"]  # 日期升序
    assert (rows[0]["total_tokens"], rows[0]["calls"]) == (100, 2)
    assert (rows[-1]["total_tokens"], rows[-1]["calls"]) == (10, 1)
    assert memory.get_llm_usage_daily(user_id=None) == []  # IS 匹配：NULL 用户单独归组


# ── 反馈样本回流导出 ──

def test_feedback_samples_join_preceding_question(memory):
    """question 取该回答前最近一条 user 消息；按反馈时间倒序（同秒按插入序）"""
    memory.save_message("s1", "user", "第一问")
    memory.save_message("s1", "assistant", "答一")
    memory.save_message("s1", "user", "第二问")
    memory.save_message("s1", "assistant", "答二")
    with memory._connect() as conn:
        rows = conn.execute(
            "SELECT id, role FROM conversations WHERE session_id = 's1' ORDER BY id"
        ).fetchall()
    q1_id, a1_id = rows[0][0], rows[1][0]
    q2_id, a2_id = rows[2][0], rows[3][0]

    memory.save_message_feedback(1, "s1", a1_id, "down")
    memory.save_message_feedback(1, "s1", a2_id, "down")

    samples = memory.get_feedback_samples("down")
    assert [s["message_id"] for s in samples] == [a2_id, a1_id]
    by_id = {s["message_id"]: s for s in samples}
    assert by_id[a1_id]["question"] == "第一问" and by_id[a1_id]["question_id"] == q1_id
    assert by_id[a2_id]["question"] == "第二问" and by_id[a2_id]["question_id"] == q2_id
    assert by_id[a1_id]["answer"] == "答一"


def test_feedback_samples_filters_rating_and_validates(memory):
    memory.save_message("s1", "user", "问")
    memory.save_message("s1", "assistant", "答")
    with memory._connect() as conn:
        mid = conn.execute("SELECT MAX(id) FROM conversations").fetchone()[0]
    memory.save_message_feedback(1, "s1", mid, "down")

    assert memory.get_feedback_samples("up") == []  # 只导出请求的评分方向
    with pytest.raises(ValueError):
        memory.get_feedback_samples("meh")
