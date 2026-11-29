"""RAG 知识库检索工具 —— 接入 Agent 的 tool_registry

提供同步（knowledge_search）与异步（knowledge_search_async）两个版本。

只返回「编号 + 来源 + 原文片段」，不返回生成后的答案：生成统一由主链路做一次，
这样来源元数据不会在中途丢失，答案才能回溯到原文档。
（此前这里调用 query()，内部已跑过一次完整生成，单次问答会触发两次 LLM 调用。）
"""

from pathlib import Path

from tools import registry
from utils.logger import get_logger

logger = get_logger(__name__)

EMPTY_HINT = (
    "个人知识库中未找到与该问题相关的内容。"
    "请如实告知用户，不要编造，也不要改用通用常识替代知识库内容。"
)

_SEARCH_DESC = (
    "在个人知识库（用户上传的 PDF/TXT/MD 文档）中检索原文片段。"
    "返回形如「[1] 来源: 文件名 + 正文」的片段列表，不是答案——你需要自己从中归纳；"
    "引用某条片段时在句末标注对应编号，如 [1]。"
    "用户明确只要某份文档的内容时，把 document 传为该文档文件名，检索范围就限定在这份文档。"
    "当用户询问知识库中的内容（项目文档、公司流程、学习资料等）时调用。"
    "普通闲聊、查天气、做计算请使用其他对应工具。"
)


def _resolve_document_doc_id(document: str) -> str | None:
    """文档名 → doc_id：登记表按文件名/stem 匹配；未登记的按索引侧同口径直接推导"""
    from knowledge.doc_registry import DocRegistry, doc_id_for

    name = (document or "").strip().strip("/")
    if not name:
        return None
    rows = DocRegistry().list_documents()
    for r in rows:
        if r["filename"] == name:
            return r["doc_id"]
    stem = Path(name).stem.lower()
    for r in rows:
        if Path(r["filename"]).stem.lower() == stem:
            return r["doc_id"]
    # 登记表没有（可能刚上传还没索引）：文件在 docs 目录时相对路径就是文件名，
    # 与索引侧 doc_id_for(rel) 同口径；索引后即可命中
    return doc_id_for(name)


def _where_for_document(document: str) -> dict | None | str:
    """解析 document 参数为检索过滤条件；解析失败返回用户话术（工具直接回给模型）"""
    if not (document or "").strip():
        return None
    doc_id = _resolve_document_doc_id(document)
    if doc_id is None:
        return f"知识库中没有找到「{document}」这份文档。请如实告知用户，不要编造。"
    return {"doc_id": doc_id}


@registry.register(description=_SEARCH_DESC)
def knowledge_search(query: str, document: str = "") -> str:
    """从知识库中检索相关片段（同步版）。

    Args:
        query: 用户的问题或查询关键词
        document: 可选，限定只检索这份文档（文件名，如 notes.md）
    """
    logger.info("RAG 工具被调用: %s, document=%s", query, document or "(全库)")
    from knowledge.passages import format_passages
    from knowledge.pipeline import retrieve_knowledge_passages

    where = _where_for_document(document)
    if isinstance(where, str):
        return where

    passages = retrieve_knowledge_passages(query, where=where)
    if not passages:
        logger.info("知识库检索无命中: %s", query)
        return EMPTY_HINT
    logger.info("知识库检索命中 %d 条片段", len(passages))
    return format_passages(passages)


@registry.register_async(description=_SEARCH_DESC)
async def knowledge_search_async(query: str, document: str = "") -> str:
    """从知识库中检索相关片段（异步版，Agent.arun 使用）。

    Args:
        query: 用户的问题或查询关键词
        document: 可选，限定只检索这份文档（文件名，如 notes.md）
    """
    import asyncio

    logger.info("RAG 工具被调用(异步): %s, document=%s", query, document or "(全库)")
    from knowledge.passages import format_passages
    from knowledge.pipeline import retrieve_knowledge_passages

    where = _where_for_document(document)
    if isinstance(where, str):
        return where

    passages = await asyncio.to_thread(retrieve_knowledge_passages, query, where=where)
    if not passages:
        logger.info("知识库检索无命中(异步): %s", query)
        return EMPTY_HINT
    logger.info("知识库检索命中 %d 条片段(异步)", len(passages))
    return format_passages(passages)
