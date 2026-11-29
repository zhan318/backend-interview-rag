"""联网搜索工具：通过 DuckDuckGo HTML 接口检索网页，无需 API Key

提供同步（web_search）与异步（web_search_async）两个版本。
"""

import asyncio
import html as _html
import os
import re
import threading
import time
import urllib.parse

import httpx

from tools import registry
from utils.logger import get_logger

logger = get_logger(__name__)

_TIMEOUT = 10.0
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
# 允许测试时用环境变量覆盖上游地址（性能测试 mock 用），默认走 DuckDuckGo
_SEARCH_URL = os.getenv("WEB_SEARCH_URL", "https://html.duckduckgo.com/html/")

# ── 进程级节流 ──
# DDG 对同 IP 短时连续请求会返回 200 风控页（无结果结构）。ReAct 一轮里 LLM 常会
# 连续调用本工具（实测一轮 4 连发全部触发风控），必须把请求拉开最小间隔。
_MIN_INTERVAL = 2.0  # 两次搜索的最小间隔（秒）
_next_allowed_ts = 0.0
_slot_lock = threading.Lock()


def _reserve_slot() -> float:
    """预留下一个可请求时间槽，返回需等待的秒数（>=0）。锁内只做时间分配，睡眠在锁外。"""
    global _next_allowed_ts
    with _slot_lock:
        now = time.monotonic()
        start = max(now, _next_allowed_ts)
        _next_allowed_ts = start + _MIN_INTERVAL
        return start - now


def _throttle_sync() -> None:
    wait = _reserve_slot()
    if wait > 0:
        time.sleep(wait)


async def _throttle_async() -> None:
    wait = _reserve_slot()
    if wait > 0:
        await asyncio.sleep(wait)

# 失败话术统一带「请勿再重试」：ReAct 循环里 LLM 看到「稍后重试/换个词试试」会反复
# 调用同一工具，把 MAX_TOOL_ROUNDS 轮次全部烧光（实测表现为 5 次失败后道歉）
_FAIL_NO_RETRY_TMPL = "{reason}。本次联网搜索不可用，请勿再重试本工具，请基于已有信息回答"


def _empty_result_message(page: str) -> str:
    """解析为 0 条时的分类话术：区分「服务异常页」与「真无结果」。

    DDG 被墙或风控时仍可能返回 200，但页面里没有结果结构——若按「没有找到相关
    结果」提示，LLM 会换关键词反复重试；必须明确告知本工具不可用并停止重试。
    """
    if 'class="result__a"' not in page:
        return ("搜索服务返回了异常页面（可能被风控或网络受限），本次联网搜索不可用，"
                "请勿再重试本工具，请基于已有信息回答")
    return "没有找到相关结果，换个关键词试试"


def _norm_args(query: str, num_results: int) -> tuple[str, int]:
    """归一化参数；query 为空返回 ("", 0) 由调用方转错误提示"""
    if not query or not query.strip():
        return "", 0
    return query.strip(), max(1, min(int(num_results), 10))


async def _fetch_page_async(query: str) -> str:
    """异步发起搜索请求，返回 HTML 页面文本（或错误信息标记）"""
    headers = {"User-Agent": _USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
            resp = await client.post(_SEARCH_URL, data={"q": query}, headers=headers)
            resp.raise_for_status()
            return resp.text
    except httpx.TimeoutException:
        logger.warning("联网搜索超时: %s", query)
        return "__TIMEOUT__"
    except Exception as e:
        logger.error("联网搜索失败: %s", e)
        return "__ERROR__:" + str(e)


@registry.register(
    description="联网搜索网页内容，获取与问题相关的最新网页结果（标题、摘要、链接）。"
                "当用户需要实时信息、最新新闻、或知识库之外的资料时调用。"
)
def web_search(query: str, num_results: int = 5) -> str:
    """通过 DuckDuckGo 检索网页结果（同步版）。

    Args:
        query: 搜索关键词，例如 "Python 异步编程 最佳实践"
        num_results: 返回结果条数，默认 5，范围 1-10
    """
    query, num_results = _norm_args(query, num_results)
    if not query:
        return "请提供搜索关键词"

    _throttle_sync()
    headers = {"User-Agent": _USER_AGENT}
    try:
        with httpx.Client(timeout=_TIMEOUT, follow_redirects=True) as client:
            resp = client.post(_SEARCH_URL, data={"q": query}, headers=headers)
            resp.raise_for_status()
            page = resp.text
    except httpx.TimeoutException:
        logger.warning("联网搜索超时: %s", query)
        return _FAIL_NO_RETRY_TMPL.format(reason="搜索超时（网络不可达或服务被限制）")
    except Exception as e:
        logger.error("联网搜索失败: %s", e)
        return _FAIL_NO_RETRY_TMPL.format(reason="联网搜索失败：" + str(e))

    results = _parse_results(page, num_results)
    if not results:
        return _empty_result_message(page)
    return _format_output(query, results)


@registry.register_async(
    description="联网搜索网页内容，获取与问题相关的最新网页结果（标题、摘要、链接）。"
                "当用户需要实时信息、最新新闻、或知识库之外的资料时调用。"
)
async def web_search_async(query: str, num_results: int = 5) -> str:
    """通过 DuckDuckGo 检索网页结果（异步版，Agent.arun 使用）。

    Args:
        query: 搜索关键词，例如 "Python 异步编程 最佳实践"
        num_results: 返回结果条数，默认 5，范围 1-10
    """
    query, num_results = _norm_args(query, num_results)
    if not query:
        return "请提供搜索关键词"

    await _throttle_async()
    page = await _fetch_page_async(query)
    if page == "__TIMEOUT__":
        return _FAIL_NO_RETRY_TMPL.format(reason="搜索超时（网络不可达或服务被限制）")
    if page.startswith("__ERROR__:"):
        return _FAIL_NO_RETRY_TMPL.format(reason="联网搜索失败：" + page[len("__ERROR__:"):])

    results = _parse_results(page, num_results)
    if not results:
        return _empty_result_message(page)
    return _format_output(query, results)


def _parse_results(page: str, num_results: int) -> list[dict]:
    # 每个结果：标题 + 链接在同一个 <a class="result__a"> 标签中
    pair_pattern = r'class="result__a"\s+href="([^"]+)"[^>]*>(.*?)</a>'
    pairs = re.findall(pair_pattern, page, re.S)
    # 摘要单独提取
    snippet_pattern = r'class="result__snippet"[^>]*>(.*?)</a>'
    snippets = re.findall(snippet_pattern, page, re.S)

    items = []
    for i, (url, title_html) in enumerate(pairs):
        if len(items) >= num_results:
            break
        real_url = _decode_url(url)
        if _is_ad(real_url):          # 跳过赞助/广告结果
            continue
        title = _clean(title_html)
        if not title:
            continue
        snippet = _clean(snippets[i]) if i < len(snippets) else ""
        items.append({
            "title": title,
            "url": real_url,
            "snippet": snippet,
        })
    return items


def _is_ad(url: str) -> bool:
    """过滤 DuckDuckGo 的赞助/广告结果（其链接指向 duckduckgo.com/y.js 追踪页）。"""
    u = url.lower()
    return ("duckduckgo.com/y.js" in u) or ("ad_domain=" in u) or ("ad_provider=" in u)


def _decode_url(ddg_url: str) -> str:
    # DuckDuckGo 把真实链接包裹在 uddg 参数中
    m = re.search(r"uddg=([^&]+)", ddg_url)
    if m:
        return urllib.parse.unquote(m.group(1))
    if ddg_url.startswith("//"):
        return "https:" + ddg_url
    return ddg_url


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)        # 去除 HTML 标签
    text = _html.unescape(text)                # 解码 HTML 实体
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_output(query: str, items: list[dict]) -> str:
    lines = ["\U0001f50d 联网搜索「" + query + "」结果（共 " + str(len(items)) + " 条）\n"]
    for i, item in enumerate(items, 1):
        lines.append(str(i) + ". " + item["title"])
        if item["snippet"]:
            lines.append("   \u21b3 " + item["snippet"])
        lines.append("   \u25b8 " + item["url"])
    return "\n".join(lines)
