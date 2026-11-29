"""文档登记表：上传文档知识库的索引治理（B1）

解决「数据越用越脏」：
- 重复索引累积重复切片 → 索引侧改为幂等 upsert（pipeline.index_documents）；
- 删除文件后向量残留（ghost chunks）→ 对账清理 + 单份文档删除接口；
- 不知道库里有什么 → 本表可列出（doc_id / 来源 / 状态 / 切片数 / 上传者）。

doc_id = sha1(相对路径)[:16]，与 Obsidian 链路同一套确定性 id 机制。
登记表只做「账本」，向量库与磁盘文件是事实来源；三方一致性由
pipeline.index_documents（增量同步）与 DELETE 接口（单份清理）维护。

存储：独立 SQLite（KNOWLEDGE_DOC_REGISTRY_PATH，默认 knowledge/doc_registry.db），
不与会话库（memory/chat_history.db）混用——知识库子系统自包含，CLI 场景无需用户体系。
"""

import sqlite3
from datetime import UTC, datetime

from utils.logger import get_logger

logger = get_logger(__name__)


def doc_id_for(rel_path: str) -> str:
    """相对路径 → 确定性文档 id（路径哈希，与文件内容无关：改内容不换 id，走增量更新）"""
    import hashlib

    return hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]


class DocRegistry:
    """文档登记表（SQLite）。每个方法独立短连接，与 Memory 层同一模式。"""

    def __init__(self, db_path: str | None = None):
        # 延迟导入避免循环依赖：config → 无；doc_registry 被 pipeline 引用
        from .config import config

        self.db_path = db_path or config.DOC_REGISTRY_PATH

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self, cursor: sqlite3.Cursor):
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'upload',   -- upload | seed（带外放进目录的文件）
                status TEXT NOT NULL DEFAULT 'pending',  -- pending（已上传待索引）| indexed
                chunk_count INTEGER NOT NULL DEFAULT 0,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                mtime REAL NOT NULL DEFAULT 0,
                uploader INTEGER,                        -- user_id；索引同步不覆盖已有值
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

    def record_upload(self, filename: str, uploader: int | None = None,
                      size_bytes: int = 0) -> str:
        """上传落盘后登记：status=pending，等 index_documents 把它置为 indexed。

        重复上传同名文件视为覆盖（与磁盘行为一致），mtime/size 以最新为准。
        """
        doc_id = doc_id_for(filename)
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, source, status, chunk_count,
                                       size_bytes, mtime, uploader)
                VALUES (?, ?, 'upload', 'pending', 0, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    status = 'pending',
                    size_bytes = excluded.size_bytes,
                    uploader = COALESCE(excluded.uploader, documents.uploader),
                    updated_at = CURRENT_TIMESTAMP
                """,
                (doc_id, filename, size_bytes, self._now_mtime(), uploader),
            )
            conn.commit()
        return doc_id

    def mark_indexed(self, doc_id: str, filename: str, chunk_count: int,
                     size_bytes: int, mtime: float) -> None:
        """索引同步后落账。带外新增的文件（未被 record_upload 登记）记 source=seed。"""
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, source, status, chunk_count,
                                       size_bytes, mtime, uploader)
                VALUES (?, ?, 'seed', 'indexed', ?, ?, ?, NULL)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    status = 'indexed',
                    chunk_count = excluded.chunk_count,
                    size_bytes = excluded.size_bytes,
                    mtime = excluded.mtime,
                    uploader = documents.uploader,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (doc_id, filename, chunk_count, size_bytes, mtime),
            )
            conn.commit()

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            rows = conn.execute(
                "SELECT doc_id, filename, source, status, chunk_count, size_bytes,"
                " mtime, uploader, updated_at FROM documents"
                " ORDER BY updated_at DESC, filename"
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, doc_id: str) -> dict | None:
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            row = conn.execute(
                "SELECT doc_id, filename, source, status, chunk_count, size_bytes,"
                " mtime, uploader, updated_at FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete(self, doc_id: str) -> bool:
        """删除登记行（向量与磁盘文件由调用方清理）。Returns: 是否确有此行。"""
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
        return cursor.rowcount > 0

    def prune(self, active_doc_ids: set[str]) -> int:
        """对账：清理不在 active_doc_ids 中的登记行（对应文件已从磁盘消失）。

        ⚠️ 调用方须先确认目录存在且可读——目录指向错误时传空集合会清光账本。
        """
        with self._connect() as conn:
            self._ensure_schema(conn.cursor())
            rows = conn.execute("SELECT doc_id FROM documents").fetchall()
            stale = [r["doc_id"] for r in rows if r["doc_id"] not in active_doc_ids]
            for doc_id in stale:
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
        if stale:
            logger.info("登记表对账清理 %d 条失效记录", len(stale))
        return len(stale)

    @staticmethod
    def _now_mtime() -> float:
        return datetime.now(UTC).timestamp()
