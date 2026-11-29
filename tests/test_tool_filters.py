"""B2 元数据过滤的工具面：两个检索工具支持按笔记/文档限定检索范围

工具把「笔记名/文档名」解析为确定性 doc_id（与索引侧同一哈希口径），
以 where={"doc_id": ...} 传给检索层——dense 侧 Chroma pre-filter，
BM25 侧先过滤再融合。
"""

import pytest

from knowledge.doc_registry import doc_id_for


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """临时 Obsidian vault + 隔离的文档登记表"""
    sub = tmp_path / "排序"
    sub.mkdir()
    (sub / "快排.md").write_text("# 快速排序\n分治思想。", encoding="utf-8")
    monkeypatch.setattr("config.OBSIDIAN_VAULT_DIR", str(tmp_path))
    monkeypatch.setattr("knowledge.config.config.DOC_REGISTRY_PATH", str(tmp_path / "reg.db"))
    return tmp_path


@pytest.fixture
def capture(monkeypatch):
    """捕获检索层收到的 where 参数（工具的真实出口是 passages 检索函数）"""
    captured = {}

    def fake_obsidian_passages(question, k=None, where=None):
        captured["obsidian"] = where
        return []

    def fake_knowledge_passages(question, k=None, where=None):
        captured["knowledge"] = where
        return []

    monkeypatch.setattr("knowledge.pipeline.retrieve_obsidian_passages", fake_obsidian_passages)
    monkeypatch.setattr("knowledge.pipeline.retrieve_knowledge_passages", fake_knowledge_passages)
    return captured


# ── Obsidian 工具 ──

def test_obsidian_note_filter_resolves_doc_id(vault, capture):
    from tools import obsidian as obs

    obs.search_obsidian_notes("讲讲分治", note="快排")

    rel = str((vault / "排序" / "快排.md").relative_to(vault))
    assert capture["obsidian"] == {"doc_id": doc_id_for(rel)}


def test_obsidian_without_note_searches_whole_vault(vault, capture):
    from tools import obsidian as obs

    obs.search_obsidian_notes("讲讲排序")
    assert capture["obsidian"] is None


def test_obsidian_unknown_note_is_honest(vault):
    from tools import obsidian as obs

    out = obs.search_obsidian_notes("x", note="不存在的笔记")
    assert "没有找到" in out


# ── knowledge 工具 ──

def test_rag_document_filter_resolves_doc_id(vault, capture):
    from knowledge.doc_registry import DocRegistry
    from tools import rag_tool as rt

    doc_id = DocRegistry().record_upload("notes.md", uploader=1)
    rt.knowledge_search("讲讲 RRF", document="notes.md")
    assert capture["knowledge"] == {"doc_id": doc_id}


def test_rag_document_stem_match(vault, capture):
    """不带后缀的文档名按 stem 匹配登记表"""
    from knowledge.doc_registry import DocRegistry
    from tools import rag_tool as rt

    doc_id = DocRegistry().record_upload("notes.md", uploader=1)
    rt.knowledge_search("x", document="notes")
    assert capture["knowledge"] == {"doc_id": doc_id}


def test_rag_unregistered_document_falls_back_to_filename_hash(vault, capture):
    """未登记文档（刚上传未索引）按索引侧同口径推导 doc_id，索引后即可命中"""
    from tools import rag_tool as rt

    rt.knowledge_search("x", document="fresh.md")
    assert capture["knowledge"] == {"doc_id": doc_id_for("fresh.md")}


def test_rag_without_document_searches_whole_kb(vault, capture):
    from tools import rag_tool as rt

    rt.knowledge_search("随便问点")
    assert capture["knowledge"] is None
