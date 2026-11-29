"""测试文档登记表与上传链路幂等索引（评估报告 A3 / B1）

不加载真实 embedding / chroma：pipeline.get_vector_store 替换为内存 FakeStore，
切片（Chunker）与目录扫描（load_directory）走真实实现——它们无模型依赖。
"""

import os
from pathlib import Path

import pytest

from knowledge import pipeline
from knowledge.config import config
from knowledge.doc_registry import DocRegistry, doc_id_for


class FakeStore:
    """内存向量库：只实现 index_documents / 删除接口用到的面。"""

    def __init__(self):
        self.items: dict[str, dict] = {}  # id → {"metadata": {...}}
        self.added_chunks = 0
        self.deleted_ids: list[str] = []

    def get(self, ids=None, include=None):
        return {
            "ids": list(self.items.keys()),
            "metadatas": [v["metadata"] for v in self.items.values()],
        }

    def delete(self, ids):
        for i in ids or []:
            self.items.pop(i, None)
            self.deleted_ids.append(i)

    def add_documents_with_ids(self, docs, ids):
        self.added_chunks += len(docs)
        for d, i in zip(docs, ids, strict=False):
            self.items[i] = {"metadata": dict(d.metadata)}

    def count(self) -> int:
        return len(self.items)


@pytest.fixture
def kb_env(tmp_path, monkeypatch):
    """隔离的文档目录 / 登记表 / 向量库，返回 (docs_dir, fake_store)"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    monkeypatch.setattr(config, "DOCS_DIR", str(docs_dir))
    monkeypatch.setattr(config, "DOC_REGISTRY_PATH", str(tmp_path / "registry.db"))
    store = FakeStore()
    monkeypatch.setattr(pipeline, "get_vector_store", lambda name=None: store)
    return docs_dir, store


def _write_doc(docs_dir: Path, name: str, content: str):
    p = docs_dir / name
    p.write_text(content, encoding="utf-8")
    return p


# ── 登记表 CRUD ──

def test_record_upload_then_mark_indexed(kb_env):
    registry = DocRegistry()
    doc_id = registry.record_upload("notes.md", uploader=7, size_bytes=123)
    assert doc_id == doc_id_for("notes.md")

    rec = registry.get(doc_id)
    assert rec["status"] == "pending" and rec["uploader"] == 7

    registry.mark_indexed(doc_id, "notes.md", chunk_count=5, size_bytes=123, mtime=1000.0)
    rec = registry.get(doc_id)
    assert rec["status"] == "indexed"
    assert rec["chunk_count"] == 5
    assert rec["uploader"] == 7  # 索引同步不覆盖上传者


def test_mark_indexed_keeps_upload_source(kb_env):
    """record_upload（upload）与 mark_indexed（seed）的 source 各自保留"""
    registry = DocRegistry()
    doc_id = registry.record_upload("a.md", uploader=1)
    registry.mark_indexed(doc_id, "a.md", 2, 10, 1.0)
    assert registry.get(doc_id)["source"] == "upload"

    seed_id = doc_id_for("b.md")
    registry.mark_indexed(seed_id, "b.md", 1, 10, 1.0)  # 带外放进目录的文件
    assert registry.get(seed_id)["source"] == "seed"


def test_record_upload_reregister_keeps_uploader(kb_env):
    """重复上传同名文件：状态回到 pending，uploader 以最新为准"""
    registry = DocRegistry()
    doc_id = registry.record_upload("a.md", uploader=1)
    registry.mark_indexed(doc_id, "a.md", 2, 10, 1.0)
    registry.record_upload("a.md", uploader=2, size_bytes=99)
    rec = registry.get(doc_id)
    assert rec["status"] == "pending" and rec["uploader"] == 2 and rec["size_bytes"] == 99


def test_registry_delete_and_prune(kb_env):
    registry = DocRegistry()
    id_a = registry.record_upload("a.md", uploader=1)
    id_b = doc_id_for("b.md")
    registry.mark_indexed(id_b, "b.md", 1, 1, 1.0)

    assert registry.delete(id_a) is True
    assert registry.delete(id_a) is False  # 再删一次：无此行
    assert registry.get(id_a) is None

    registry.prune({id_b})  # b 仍活跃
    assert registry.get(id_b) is not None
    registry.prune(set())   # b 也失效
    assert registry.get(id_b) is None


# ── 幂等索引 ──

def test_index_idempotent_no_duplicate(kb_env):
    """重复索引不累积切片：第二次执行零写入、计数与登记不变"""
    docs_dir, store = kb_env
    _write_doc(docs_dir, "a.md", "# 排序\n快速排序使用分治思想。")
    _write_doc(docs_dir, "b.md", "# 堆\n堆排序基于二叉堆。")

    first = pipeline.index_documents()
    assert first == store.count() == 2
    assert store.added_chunks == 2

    second = pipeline.index_documents()
    assert second == first          # 幂等：返回值一致
    assert store.added_chunks == 2  # 未变文件零写入
    assert len(store.items) == 2

    docs = DocRegistry().list_documents()
    assert {d["filename"] for d in docs} == {"a.md", "b.md"}
    assert all(d["status"] == "indexed" and d["chunk_count"] == 1 for d in docs)


def test_index_updates_changed_file(kb_env):
    docs_dir, store = kb_env
    p = _write_doc(docs_dir, "a.md", "# v1\n旧内容。")
    pipeline.index_documents()
    old_ids = set(store.items)

    # 新内容 + 明确推进 mtime（避免同秒写入 mtime 相同被判为未变更）
    p.write_text("# v2\n新内容长了很多，足以生成不同的切片集合。", encoding="utf-8")
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 100))
    pipeline.index_documents()

    assert store.added_chunks == 2     # 首次 1 片 + 更新重写 1 片
    # 确定性 id 按路径哈希生成，内容更新不换 id：同一 id 先删旧切片再写新内容
    old_id = next(iter(old_ids))
    assert old_id in store.deleted_ids
    assert old_id in store.items
    assert len(store.items) == 1


def test_index_removes_deleted_file_and_prunes_registry(kb_env):
    """磁盘删文件后再索引：ghost chunks 与登记行一并清理"""
    docs_dir, store = kb_env
    _write_doc(docs_dir, "a.md", "# A\n内容甲。")
    _write_doc(docs_dir, "b.md", "# B\n内容乙。")
    pipeline.index_documents()
    assert store.count() == 2

    (docs_dir / "b.md").unlink()
    pipeline.index_documents()

    assert store.count() == 1
    remaining_metas = [v["metadata"] for v in store.items.values()]
    assert all(m["doc_id"] == doc_id_for("a.md") for m in remaining_metas)
    registry = DocRegistry()
    assert registry.get(doc_id_for("b.md")) is None     # 登记行被对账清理
    assert registry.get(doc_id_for("a.md")) is not None


def test_index_empty_dir_clears_vectors_and_registry(kb_env):
    """目录存在但为空：视为用户清空，向量与登记一并清掉；目录不存在则不动库"""
    docs_dir, store = kb_env
    _write_doc(docs_dir, "a.md", "# A\n内容。")
    pipeline.index_documents()
    assert store.count() == 1

    (docs_dir / "a.md").unlink()
    assert pipeline.index_documents() == 0
    assert store.count() == 0
    assert DocRegistry().list_documents() == []

    # 目录整个消失：跳过索引不动库（防配置指错清光账本）
    docs_dir.rmdir()
    count_before = store.count()
    assert pipeline.index_documents() == count_before
    assert store.count() == count_before


def test_index_cleans_legacy_chunks_without_doc_id(kb_env):
    """迁移：A3 之前入库的切片没有确定性 doc_id（重复索引会累积的根源），索引时清掉重写"""
    docs_dir, store = kb_env
    store.items["legacy_uuid_1"] = {"metadata": {"source": "old.md"}}  # 无 doc_id 的存量
    _write_doc(docs_dir, "a.md", "# A\n内容。")

    assert pipeline.index_documents() == 1
    assert "legacy_uuid_1" not in store.items
    # 存量清掉后只剩带确定性 id 的新切片，可参与后续增量对比
    assert all(m["metadata"].get("doc_id") for m in store.items.values())


def test_index_invalidates_retrieval_cache(kb_env, monkeypatch):
    """索引变更必须触发统一失效（BM25 + 查询级缓存同时机），否则旧索引进场漏给用户"""
    called = []
    monkeypatch.setattr("knowledge.pipeline.invalidate_retrieval_caches",
                        lambda col=None: called.append(col))
    docs_dir, store = kb_env
    _write_doc(docs_dir, "a.md", "# A\n内容。")
    pipeline.index_documents()
    assert called == [config.COLLECTION_NAME]
