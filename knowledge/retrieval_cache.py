"""查询级检索结果缓存（评估报告 5.4）

为什么：retrieve() 的三段（dense 编码 + BM25 打分 + Cross-Encoder 精排）CPU 成本高
（精排单次实测 ~6.4s），重复问题全部重算属于白烧。「刚问过又问一遍」
（界面刷新、重试、连续追问同一主题）是真实高频场景。

失效策略（两层）：
1. 主动失效：索引变更处调用 clear(collection)（与 invalidate_bm25 同时机——
   索引变了旧结果必然作废），见 pipeline.invalidate_retrieval_caches；
2. TTL 兜底：窗口外一律重算，防主动失效漏点（如带外改动 docs 目录）。

线程安全：检索经 asyncio.to_thread 进线程池，锁保护 LRU 结构。
缓存的是 (dense, bm25, merged) 三元组的引用，调用方只读（现有链路满足）。
TTL <= 0 时完全关闭（测试默认关闭，避免进程级缓存串味）。
"""

import threading
import time
from collections import OrderedDict

from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalCache:
    """LRU + TTL 双限。按 collection 分桶，支持单库失效。

    ttl=None（默认）时每次 get/put 实时读 config.RETRIEVE_CACHE_TTL——
    配置覆盖（含测试置 0）立即生效；显式传值则固化（单测控制过期行为用）。
    """

    def __init__(self, maxsize: int = 256, ttl: float | None = None):
        self._maxsize = maxsize
        self._ttl = ttl
        self._lock = threading.Lock()
        # {collection: {key: (expires_at, value)}}，value 为检索结果三元组
        self._data: dict[str, OrderedDict] = {}
        self.hits = 0
        self.misses = 0

    def _ttl_now(self) -> float:
        if self._ttl is not None:
            return self._ttl
        from .config import config

        return config.RETRIEVE_CACHE_TTL

    @staticmethod
    def make_key(question: str, k: int, where: dict | None) -> tuple:
        """(问题, top_k, 过滤条件) —— where 冻结为可哈希的排序项元组。

        where 目前只有平面 dict（doc_id 过滤），sorted items 足够；
        嵌套 $and 结构不在本项目用法内。
        """
        frozen = tuple(sorted((where or {}).items())) or None
        return (question, k, frozen)

    def get(self, collection: str, key: tuple):
        if self._ttl_now() <= 0:
            return None
        with self._lock:
            bucket = self._data.get(collection)
            item = bucket.get(key) if bucket else None
            if item is None:
                self.misses += 1
                return None
            expires_at, value = item
            if expires_at < time.monotonic():
                bucket.pop(key, None)
                self.misses += 1
                return None
            bucket.move_to_end(key)
            self.hits += 1
            return value

    def put(self, collection: str, key: tuple, value) -> None:
        ttl = self._ttl_now()
        if ttl <= 0:
            return
        with self._lock:
            bucket = self._data.setdefault(collection, OrderedDict())
            bucket[key] = (time.monotonic() + ttl, value)
            bucket.move_to_end(key)
            while len(bucket) > self._maxsize:
                bucket.popitem(last=False)

    def clear(self, collection: str | None = None) -> None:
        """失效：collection=None 清全部；传名单清该库（索引变更是按库发生的）。"""
        with self._lock:
            if collection is None:
                self._data.clear()
            else:
                self._data.pop(collection, None)
        logger.info("检索结果缓存已失效: %s", collection or "全部")


_cache = RetrievalCache()


def get_retrieval_cache() -> RetrievalCache:
    """进程级单例。TTL 取自 knowledge.config（每次 get/put 实时读，便于测试覆盖）。"""
    return _cache
