"""5.3 多样性截选 + 5.4 检索结果缓存 的单元测试"""

import time

from langchain_core.documents import Document

from knowledge.hybrid import diversify_by_doc
from knowledge.retrieval_cache import RetrievalCache, get_retrieval_cache


def _doc(content: str, doc_id: str) -> Document:
    return Document(page_content=content, metadata={"doc_id": doc_id})


# ── diversify_by_doc（5.3） ──

def test_diversify_caps_per_doc():
    docs = [_doc("a1", "A"), _doc("a2", "A"), _doc("a3", "A"), _doc("b1", "B"), _doc("c1", "C")]
    out = diversify_by_doc(docs, top_k=3, max_per_doc=1)
    assert [d.metadata["doc_id"] for d in out] == ["A", "B", "C"], "同一文档不得占满 top_k"


def test_diversify_fills_when_quota_unfilled():
    """单文档语料名额不满：放宽上限补齐，排序不乱、top_k 拿满"""
    docs = [_doc("a1", "A"), _doc("a2", "A"), _doc("a3", "A")]
    out = diversify_by_doc(docs, top_k=3, max_per_doc=1)
    assert [d.page_content for d in out] == ["a1", "a2", "a3"]


def test_diversify_disabled():
    docs = [_doc("a1", "A"), _doc("a2", "A")]
    assert diversify_by_doc(docs, 2, 0) == docs  # max_per_doc=0 关闭约束


def test_diversify_falls_back_to_source_key():
    d1 = Document(page_content="x", metadata={"source": "a.md"})
    d2 = Document(page_content="y", metadata={"source": "a.md"})
    d3 = Document(page_content="z", metadata={"source": "b.md"})
    out = diversify_by_doc([d1, d2, d3], top_k=2, max_per_doc=1)
    assert [d.metadata["source"] for d in out] == ["a.md", "b.md"]


def test_diversify_empty_and_degenerate():
    assert diversify_by_doc([], 3, 1) == []
    assert diversify_by_doc([_doc("a", "A")], 3, 1) == [_doc("a", "A")]


# ── RetrievalCache（5.4） ──

def test_cache_hit_miss_and_lru_eviction():
    c = RetrievalCache(maxsize=2, ttl=60)
    c.put("col", ("q1", 3, None), "v1")
    c.put("col", ("q2", 3, None), "v2")
    assert c.get("col", ("q1", 3, None)) == "v1"
    c.put("col", ("q3", 3, None), "v3")                       # LRU：q2 最久未用被淘汰
    assert c.get("col", ("q2", 3, None)) is None
    assert c.get("col", ("q3", 3, None)) == "v3"
    assert (c.hits, c.misses) == (2, 1)


def test_cache_ttl_expiry():
    c = RetrievalCache(ttl=0.05)
    c.put("col", ("q", 3, None), "v")
    assert c.get("col", ("q", 3, None)) == "v"
    time.sleep(0.06)
    assert c.get("col", ("q", 3, None)) is None               # TTL 兜底失效


def test_cache_collection_isolation_and_clear():
    c = RetrievalCache(ttl=60)
    c.put("col1", ("q", 3, None), "v1")
    c.put("col2", ("q", 3, None), "v2")
    c.clear("col1")                                            # 单库失效（索引按库变更）
    assert c.get("col1", ("q", 3, None)) is None
    assert c.get("col2", ("q", 3, None)) == "v2"
    c.clear()
    assert c.get("col2", ("q", 3, None)) is None


def test_cache_where_in_key():
    """where 是 key 的一部分（经 make_key 冻结）：不同过滤范围互不串结果"""
    c = RetrievalCache(ttl=60)
    key_a = RetrievalCache.make_key("q", 3, {"doc_id": "a"})
    key_b = RetrievalCache.make_key("q", 3, {"doc_id": "b"})
    key_all = RetrievalCache.make_key("q", 3, None)
    assert key_a != key_b != key_all

    c.put("col", key_a, "va")
    assert c.get("col", key_a) == "va"
    assert c.get("col", key_b) is None
    assert c.get("col", key_all) is None


def test_singleton_reads_config_ttl(monkeypatch):
    """TTL=None 时实时读 config：置 0 立即关闭（测试隔离的基石）"""
    from knowledge.config import config

    cache = get_retrieval_cache()
    cache.clear()
    monkeypatch.setattr(config, "RETRIEVE_CACHE_TTL", 300)
    cache.put("col", ("q", 3, None), "v")
    assert cache.get("col", ("q", 3, None)) == "v"
    monkeypatch.setattr(config, "RETRIEVE_CACHE_TTL", 0)
    assert cache.get("col", ("q", 3, None)) is None            # TTL=0 → 完全关闭
    cache.clear()
