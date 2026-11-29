"""A2 检索能力下沉：knowledge_base（上传文档）与 Obsidian 共用同一套两阶段检索

不加载真实 embedding / chroma / reranker：
- FakeStore 提供 dense search 替身 + BM25 语料构建所需的 get 面；
- rerank_guarded 替身按需返回截断或空（模拟阈值拒答），不加载 Cross-Encoder。
BM25（tokenize_chinese + rank_bm25）走真实实现，验证融合链路真实可用。
"""

import pytest
from langchain_core.documents import Document

from knowledge import pipeline
from knowledge.config import config
from knowledge.hybrid import invalidate_bm25


class FakeStore:
    """内存向量库：dense 检索按「查询词是否出现在正文」模拟语义命中，支持 where 过滤。"""

    def __init__(self, docs, collection_name="fake"):
        self.collection_name = collection_name
        self._docs = docs
        self.search_where: list = []  # 记录 search 收到的 where 参数

    def search(self, query, k=None, where=None):
        self.search_where.append(where)
        terms = [t for t in query.split() if t]
        hits = [d for d in self._docs if any(t in d.page_content for t in terms)]
        if where:
            from knowledge.pipeline import _matches_where
            hits = [d for d in hits if _matches_where(d.metadata or {}, where)]
        return hits[:k] if k else hits

    def get(self, ids=None, include=None):
        return {
            "ids": [str(i) for i in range(len(self._docs))],
            "documents": [d.page_content for d in self._docs],
            "metadatas": [dict(d.metadata) for d in self._docs],
        }

    def count(self):
        return len(self._docs)


DOCS = [
    Document(page_content="快速排序使用分治思想，选基准 pivot 递归排序", metadata={"source": "docs/快排.md", "doc_id": "a"}),
    Document(page_content="堆排序基于二叉堆，不断取出堆顶与末尾交换", metadata={"source": "docs/堆.md", "doc_id": "b"}),
    Document(page_content="冒泡排序是相邻元素两两比较交换的简单排序算法", metadata={"source": "docs/冒泡.md", "doc_id": "c"}),
    Document(page_content="Redis 是内存键值数据库，支持字符串与哈希结构与持久化", metadata={"source": "docs/redis.md", "doc_id": "d"}),
]
# ⚠️ 语料 ≥ 3 篇：BM25Okapi 在「词频恰为 N/2」时 idf=0（2 篇语料全词退化），
# 小语料测试会得到全 0 分数，属 BM25Okapi 数学性质而非实现 bug。


@pytest.fixture(autouse=True)
def _clean_bm25_cache():
    """BM25 语料按 collection 名缓存，测试前后清空避免串味"""
    invalidate_bm25()
    yield
    invalidate_bm25()


@pytest.fixture
def kb_store(monkeypatch):
    """FakeStore 顶替 get_vector_store（两条链路都经此工厂取库）"""
    store = FakeStore(DOCS, collection_name="fake_kb")
    monkeypatch.setattr(pipeline, "get_vector_store", lambda name=None: store)
    return store


def test_knowledge_passages_go_through_two_stage(kb_store, monkeypatch):
    """上传文档链路不再是纯 dense top3：RRF 融合 + 精排替身共同产出片段"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )
    passages = pipeline.retrieve_knowledge_passages("快速排序")

    assert passages, "两阶段检索应命中快排笔记"
    texts = [str(p) for p in passages]
    assert any("快速排序" in t for t in texts)


def test_knowledge_threshold_rejects_irrelevant(kb_store, monkeypatch):
    """精排全部低于阈值 → 片段为空；query() 明确拒答而非硬塞资料（此前上传链路无此判定）"""
    monkeypatch.setattr("knowledge.reranker.rerank_guarded",
                        lambda q, cands, top_n, threshold: [])
    assert pipeline.retrieve_knowledge_passages("完全不相关的问题") == []
    assert pipeline.query("完全不相关的问题") == "（知识库中未找到相关内容）"


def test_obsidian_wrapper_keeps_signature(kb_store, monkeypatch):
    """retrieve_obsidian 保持 (dense, bm25, merged) 三元组签名（eval 脚本依赖）"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )
    dense, bm25, merged = pipeline.retrieve_obsidian("快速排序")

    assert any("快速排序" in d.page_content for d in dense)   # dense 命中
    assert any("快速排序" in d.page_content for d in bm25)    # BM25 真实分词命中
    assert merged and "快速排序" in merged[0].page_content    # 融合精排后仍在


def test_query_generates_with_shared_retrieval(kb_store, monkeypatch):
    """query() 用两阶段检索的产物拼上下文再生成（而非 as_retriever top3）"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )
    captured = {}

    def fake_chain_invoke(inputs):
        captured.update(inputs)
        return "基于上下文的答案"

    class FakeChain:
        invoke = staticmethod(fake_chain_invoke)

    monkeypatch.setattr(pipeline, "_chain", None)
    monkeypatch.setattr(pipeline, "_build_chain", lambda: FakeChain())
    answer = pipeline.query("快速排序")

    assert answer == "基于上下文的答案"
    assert "快速排序" in captured["context"]       # 上下文来自两阶段检索
    assert captured["question"] == "快速排序"


def test_query_sanitizes_fabricated_citations(kb_store, monkeypatch):
    """固定 RAG 链路出口清洗越界角标：检索只命中 1 条，[1] 合法、[9] 是编造"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )

    class FakeChain:
        @staticmethod
        def invoke(inputs):
            return "答案引用了存在的 [1] 和编造的 [9]"

    monkeypatch.setattr(pipeline, "_chain", FakeChain())
    answer = pipeline.query("快速排序")

    assert "[9]" not in answer
    assert "[1]" in answer


# ── B2：where 元数据过滤 ──

def test_matches_where_operators():
    from knowledge.pipeline import _matches_where

    assert _matches_where({"doc_id": "a"}, {"doc_id": "a"}) is True
    assert _matches_where({"doc_id": "a"}, {"doc_id": "b"}) is False
    assert _matches_where({"doc_id": "a"}, {"doc_id": {"$eq": "a"}}) is True
    assert _matches_where({"doc_id": "a"}, {"doc_id": {"$in": ["a", "b"]}}) is True
    assert _matches_where({"doc_id": "a"}, {"doc_id": {"$in": ["b"]}}) is False
    assert _matches_where(
        {"doc_id": "a", "mtime": 1.0}, {"$and": [{"doc_id": "a"}, {"mtime": 1.0}]}
    ) is True
    assert _matches_where({"doc_id": "a"}, {"mtime": 1.0}) is False  # 缺键不满足


def test_where_filters_both_legs(kb_store, monkeypatch):
    """where 过滤两路生效：dense 侧 pre-filter，BM25 侧先过滤再融合，结果只含目标文档"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )
    dense, bm25, merged = pipeline.retrieve(
        "堆排序", "fake_collection", where={"doc_id": "b"}
    )

    assert kb_store.search_where[-1] == {"doc_id": "b"}   # dense 侧收到过滤条件
    assert all(d.metadata["doc_id"] == "b" for d in dense)
    assert all(d.metadata["doc_id"] == "b" for d in bm25)  # BM25 侧同样被过滤
    assert merged and merged[0].metadata["doc_id"] == "b"


def test_where_no_match_returns_empty(kb_store, monkeypatch):
    """过滤条件无匹配：两路皆空、merged 为空（上层拒答），而不是全库乱搜"""
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )
    dense, bm25, merged = pipeline.retrieve(
        "堆排序", "fake_collection", where={"doc_id": "不存在"}
    )
    assert dense == [] and bm25 == [] and merged == []


# ── 5.4：查询级缓存接线 ──

def test_retrieve_cache_hit_skips_store(kb_store, monkeypatch):
    """相同 (collection, question, k, where) 在 TTL 内复用结果，不再触达向量库"""
    from knowledge.retrieval_cache import get_retrieval_cache

    monkeypatch.setattr(config, "RETRIEVE_CACHE_TTL", 300)
    get_retrieval_cache().clear()
    monkeypatch.setattr(
        "knowledge.reranker.rerank_guarded",
        lambda q, cands, top_n, threshold: cands[:top_n],
    )

    pipeline.retrieve("快速排序", "c1")
    n1 = len(kb_store.search_where)
    pipeline.retrieve("快速排序", "c1")
    assert len(kb_store.search_where) == n1            # 命中缓存，未触达向量库
    pipeline.retrieve("快速排序", "c1", where={"doc_id": "b"})
    assert len(kb_store.search_where) == n1 + 1        # where 进 key → 未命中
    get_retrieval_cache().clear()
