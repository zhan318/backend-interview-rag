import asyncio
import json
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, field_validator

from agent.agent import Agent
from auth import create_new_session as auth_create_session
from auth import delete_user_session as auth_delete_session
from auth import (
    get_default_session,
    github_exchange_code,
    github_get_auth_url,
    github_get_user,
    github_login,
    verify_token,
)
from auth import get_session_history as auth_get_session_history
from auth import get_user_info as auth_get_user_info
from auth import get_user_sessions_list as auth_get_sessions
from auth import login as auth_login
from auth import logout as auth_logout
from auth import register as auth_register
from auth import update_display_name as auth_update_display_name
from auth import update_password as auth_update_password
from chatbot.chatbot import MODEL_PRESETS, get_available_models, get_default_provider
from config import LLM_PROVIDER, MODEL_CATALOG
from knowledge.config import config as kb_config
from knowledge.doc_registry import DocRegistry
from knowledge.pipeline import index_documents, index_obsidian
from knowledge.pipeline import query as rag_query
from memory.memory import Memory
from utils.logger import get_logger
from utils.metrics import (
    HTTP_IN_PROGRESS,
    observe_http,
    render_metrics,
)
from utils.observability import normalize_request_id, request_id_var

logger = get_logger(__name__)

# 用户级 LLM 密钥存储（建表在 Memory.__init__ 中完成）
memory = Memory()

# ═══════════════════════════════════════════
#  统一错误响应格式
# ═══════════════════════════════════════════

def error_response(status_code: int, code: str, message: str, detail: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "detail": detail or message,
            }
        },
    )


app = FastAPI(
    title="后端面经 RAG Agent API",
    description="基于 DeepSeek + RAG 的智能 Agent 服务",
    version="1.0.0"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时自动索引 Obsidian + 启动文件监视器；关闭时清理资源"""
    from pathlib import Path

    from config import OBSIDIAN_VAULT_DIR

    # ── startup ──
    # 关键配置校验：JWT_SECRET 必须固定，否则重启后所有已签发 token 失效（前端 401）。
    # 生产环境直接阻断启动，本地开发仅告警（避免本地随手跑时被卡死）。
    from memory.memory import JWT_SECRET_CONFIGURED
    if not JWT_SECRET_CONFIGURED:
        _is_prod = bool(
            os.getenv("RENDER") or os.getenv("VERCEL")
            or os.getenv("ENVIRONMENT", "").lower() == "production"
        )
        if _is_prod:
            raise RuntimeError(
                "JWT_SECRET 未配置：生产环境必须显式设置 JWT_SECRET，"
                "否则每次启动都会随机生成密钥，重启后所有登录 token 失效。"
            )
        logger.warning(
            "JWT_SECRET 未在 .env 中配置，已使用随机生成的临时密钥；"
            "重启服务后所有已签发 token 将失效（前端会 401）。"
            "建议在 .env 固定 JWT_SECRET：python -c \"import secrets; print(secrets.token_hex(32))\""
        )

    # 关键配置校验：嵌入模型必须在白名单内，否则启动即失败。
    # 注意：必须放在下面 Obsidian 索引的 try/except 之外 —— 那里会把异常降级成 warning，
    # 配置错误若被吞掉，服务会带着「英文模型跑中文检索」的静默降级继续运行。
    # 该函数只做字符串校验，不加载模型，零启动成本。
    from knowledge.embeddings import validate_embedding_config
    validate_embedding_config()

    if OBSIDIAN_VAULT_DIR and Path(OBSIDIAN_VAULT_DIR).exists():
        # 指纹校验必须放在下面的 try 之外：collection 里存的是旧 embedding 模型
        # 生成的向量时，检索会静默返回无关结果，必须在启动阶段直接阻断。
        from config import OBSIDIAN_COLLECTION
        from knowledge.vector_store import get_vector_store
        store = get_vector_store(OBSIDIAN_COLLECTION)
        try:
            if store.count() == 0:
                logger.info("Obsidian collection 为空，启动时自动索引...")
                result = index_obsidian(force=False)
                logger.info(
                    "Obsidian 启动索引完成: %d 文件 / %d 切片",
                    result.get("indexed_files", 0), result.get("chunks", 0),
                )
        except Exception as e:
            logger.warning("Obsidian 启动自动索引失败（不影响主服务）: %s", e)
    try:
        from knowledge.obsidian_watcher import start_obsidian_watcher
        start_obsidian_watcher()
    except Exception as e:
        logger.warning("启动 Obsidian 监视器失败（不影响主服务）: %s", e)

    # ── 连接 MCP servers 并注册工具（若已配置 mcp_config.json）──
    try:
        from mcp_client import get_mcp_manager, register_mcp_tools
        mcp = get_mcp_manager()
        # 首次启动需下载 npx server 包，给足超时时间
        mcp.start(timeout=90)
        register_mcp_tools(mcp)
    except Exception as e:
        logger.warning("启动 MCP 客户端失败（不影响主服务）: %s", e)

    yield  # 应用运行中

    # ── shutdown ──
    pass


app.router.lifespan_context = lifespan

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════
#  Rate Limiting（内存实现，无需额外依赖）
#  注册顺序：本中间件必须在 observability 之前定义 —— FastAPI 后注册者在外层，
#  这样 observability 才能看到被限流直接拒绝的 429。
# ═══════════════════════════════════════════

_rate_limit_store: dict[str, list] = defaultdict(list)
_RATE_LIMIT_WINDOW = 60       # 窗口（秒）
# 窗口内最大请求数（支持环境变量覆盖，性能测试时临时调高；默认 30）
_RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "30"))
_RATE_SENSITIVE_MAX = 5       # 敏感接口（登录/注册）窗口内最大请求数

_SENSITIVE_PATHS = {"/auth/login", "/auth/register"}


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = _RATE_LIMIT_WINDOW
    max_req = _RATE_SENSITIVE_MAX if request.url.path in _SENSITIVE_PATHS else _RATE_LIMIT_MAX

    # 清理窗口外的旧记录
    key = f"{client_ip}:{request.url.path}"
    _rate_limit_store[key] = [t for t in _rate_limit_store[key] if now - t < window]

    if len(_rate_limit_store[key]) >= max_req:
        logger.warning("限流触发: %s %s", client_ip, request.url.path)
        return error_response(429, "RATE_LIMITED", "请求过于频繁，请稍后再试")

    _rate_limit_store[key].append(now)
    return await call_next(request)


# ═══════════════════════════════════════════
#  请求日志 + RED 指标中间件（最外层）
# ═══════════════════════════════════════════

_METRICS_PATH = "/metrics"
# 超过该耗时打 WARN，便于从日志里直接捞出慢请求（毫秒）
_SLOW_REQUEST_MS = float(os.getenv("SLOW_REQUEST_MS", "1000"))


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """为每个请求绑定 request_id，并记录 RED 指标（Rate / Errors / Duration）。

    request_id 来源：优先复用上游网关传入的 X-Request-ID（便于跨服务串联），
    格式非法则丢弃重生成（防日志注入），最后通过响应头回传给客户端，
    用户报障时贴一个 ID 就能定位全部日志。
    """
    # 指标抓取本身不计入指标，否则 /metrics 的调用会污染 RED 统计
    if request.url.path == _METRICS_PATH:
        return await call_next(request)

    rid = normalize_request_id(request.headers.get("X-Request-ID"))
    request.state.request_id = rid  # 异常处理器在 ContextVar 重置后仍能读到
    token = request_id_var.set(rid)
    method = request.method
    HTTP_IN_PROGRESS.labels(method=method).inc()
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        duration_s = time.perf_counter() - started
        # 路由匹配在 call_next 内部完成，所以 path 标签必须在这之后取模板
        path = observe_http(request, status_code, duration_s)
        HTTP_IN_PROGRESS.labels(method=method).dec()
        duration_ms = duration_s * 1000

        if status_code >= 500:
            logger.error("%s %s → %d (%.0fms)", method, path, status_code, duration_ms)
        elif status_code >= 400 or duration_ms >= _SLOW_REQUEST_MS:
            logger.warning("%s %s → %d (%.0fms)", method, path, status_code, duration_ms)
        else:
            logger.info("%s %s → %d (%.0fms)", method, path, status_code, duration_ms)

        request_id_var.reset(token)


# ═══════════════════════════════════════════
#  全局异常处理
# ═══════════════════════════════════════════

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning("HTTP异常 %d: %s %s", exc.status_code, request.method, request.url.path)
    return error_response(exc.status_code, "HTTP_ERROR", exc.detail)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """未捕获异常统一兜底。

    安全要点：**不把 str(exc) 返回给客户端**。异常信息常含文件路径、SQL 片段、
    上游 API 的原始报错（甚至密钥），只进服务端日志；客户端拿到 request_id，
    运维用它在日志里定位同一次请求。
    """
    logger.error(
        "未处理异常 %s %s: %s", request.method, request.url.path, exc, exc_info=True
    )
    return error_response(
        500,
        "INTERNAL_ERROR",
        "服务器内部错误",
        f"请稍后重试；排查请提供服务端日志中的 request_id={getattr(request.state, 'request_id', '-')}",
    )


# ═══════════════════════════════════════════
#  Agent 实例池（LRU 上限管理，防止无上限增长导致内存膨胀）
# ═══════════════════════════════════════════

_AGENT_POOL_MAX = int(os.getenv("AGENT_POOL_MAX", "200"))
_pool_lock = threading.Lock()


class AgentPool:
    """按 session_id 管理的 Agent 实例池（LRU 淘汰）。

    - 命中 session 时移到队尾（最近使用）
    - 超上限时淘汰最久未用的实例（队首）
    - 线程安全（FastAPI 并发请求）
    - 淘汰只释放内存中的实例壳，**不清任何数据**（历史在 SQLite，向量记忆在 Chroma）
    """

    def __init__(self, max_size: int = _AGENT_POOL_MAX):
        self._pool: OrderedDict[str, Agent] = OrderedDict()
        self.max_size = max(1, max_size)

    def get(self, session_id: str) -> Agent:
        with _pool_lock:
            agent = self._pool.get(session_id)
            if agent is not None:
                # 命中：标记为最近使用
                self._pool.move_to_end(session_id)
                return agent
            # 未命中：创建并加入
            agent = Agent(session_id)
            self._pool[session_id] = agent
            self._evict_if_needed()
            return agent

    def _evict_if_needed(self):
        """超出容量时淘汰最久未用的实例（不删除任何持久化数据）。"""
        while len(self._pool) > self.max_size:
            _, evicted = self._pool.popitem(last=False)  # 队首 = 最久未用
            logger.info("Agent 池淘汰实例: %s（当前 %d/%d）", evicted.session_id, len(self._pool), self.max_size)

    def size(self) -> int:
        with _pool_lock:
            return len(self._pool)

    def clear(self):
        """清空池（测试/运维用）"""
        with _pool_lock:
            self._pool.clear()


_agent_pool = AgentPool()


def get_agent(session_id: str) -> Agent:
    """按 session_id 获取或创建 Agent 实例（LRU 池，上限 _AGENT_POOL_MAX）"""
    return _agent_pool.get(session_id)


# ═══════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════

class ChatRequest(BaseModel):
    message: str
    # 空 = 未指定，路由层解析为当前用户的默认会话（会话归属见 _resolve_chat_session_id）
    session_id: str = ""
    model_provider: str = LLM_PROVIDER
    mode: str = "workspace"  # workspace | interview
    # 深度思考开关：None = 用服务端默认（config.LLM_THINKING，默认关闭）
    thinking: bool | None = None
    # 型号覆盖：空 = 用该厂商默认型号（.env 的 *_MODEL）
    model: str = ""

    @field_validator("message")
    @classmethod
    def _message_not_blank(cls, v: str) -> str:
        """空/纯空白消息直接 422，不让它进 Agent 链路（上游 LLM 会 400 且原文不能透出）。"""
        v = v.strip()
        if not v:
            raise ValueError("消息不能为空")
        return v


class LLMKeyRequest(BaseModel):
    """用户级 LLM 密钥：前端切换器用，每个用户可填自己的各厂商 key"""
    provider: str                       # deepseek | glm | qwen
    api_key: str
    base_url: str = ""                  # 可选，缺省用该厂商默认 base_url
    model: str = ""                     # 可选，缺省用该厂商默认模型


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    model_provider: str = LLM_PROVIDER


class AuthRegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class AuthLoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    success: bool
    message: str = ""
    token: str = ""
    session_id: str = ""
    user_id: int = 0


class UpdateProfileRequest(BaseModel):
    display_name: str


class UpdatePasswordRequest(BaseModel):
    old_password: str
    new_password: str


class UserProfileResponse(BaseModel):
    id: int
    username: str
    email: str
    display_name: str
    created_at: str = ""


class KnowledgeQueryRequest(BaseModel):
    question: str


class KnowledgeQueryResponse(BaseModel):
    answer: str


class MBTIAnalyzeRequest(BaseModel):
    ideal_role: str
    answers: list[int]


class MBTIExportRequest(BaseModel):
    mbti: str
    ideal_role: str = ""
    analysis: str = ""
    scores: dict = {}


class InterviewSaveRequest(BaseModel):
    session_id: str


class NoteSaveRequest(BaseModel):
    title: str = ""
    content: str
    # 可选保存目录（vault 内相对路径，如「工作台笔记」「学习/Python」）。
    # 空 = 用默认目录「工作台笔记」；后端会做逐段消毒 + 路径逃逸拒绝
    folder: str = ""


class FeedbackRequest(BaseModel):
    """消息点赞/点踩请求"""
    session_id: str
    message_id: int
    rating: str  # 'up' | 'down'


class SessionUpdateRequest(BaseModel):
    label: str


class SessionSaveRequest(BaseModel):
    session_id: str


# ═══════════════════════════════════════════
#  通用接口
# ═══════════════════════════════════════════

# ═══════════════════════════════════════════
#  认证依赖
# ═══════════════════════════════════════════

async def get_current_user(authorization: str = Header("")):
    """从 Authorization header 解析用户"""
    if not authorization:
        raise HTTPException(status_code=401, detail="未提供认证信息")
    token = authorization.replace("Bearer ", "").strip()
    user_id = verify_token(token)
    if user_id is None:
        raise HTTPException(status_code=401, detail="token 无效或已过期")
    return user_id


# ═══════════════════════════════════════════
#  认证接口
# ═══════════════════════════════════════════

@app.post("/auth/register", response_model=AuthResponse)
async def register_endpoint(request: AuthRegisterRequest):
    """用户注册"""
    if len(request.password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")
    success, result = auth_register(request.username, request.email, request.password)
    if not success:
        raise HTTPException(status_code=400, detail=result)
    # result is token
    user_id = verify_token(result)
    session_id = get_default_session(user_id) or f"u{user_id}_default"
    return AuthResponse(success=True, token=result, session_id=session_id, user_id=user_id, message="注册成功")


@app.post("/auth/login", response_model=AuthResponse)
async def login_endpoint(request: AuthLoginRequest):
    """用户登录"""
    success, result = auth_login(request.username, request.password)
    if not success:
        raise HTTPException(status_code=401, detail=result)
    user_id = verify_token(result)
    session_id = get_default_session(user_id) or f"u{user_id}_default"
    return AuthResponse(success=True, token=result, session_id=session_id, user_id=user_id, message="登录成功")


@app.post("/auth/logout")
async def logout_endpoint(authorization: str = Header("")):
    """用户登出"""
    token = authorization.replace("Bearer ", "").strip()
    auth_logout(token)
    return {"success": True, "message": "已登出"}


# ========== GitHub OAuth2.0 登录 ==========

@app.get("/auth/github/login")
async def github_login_endpoint():
    """跳转到 GitHub 授权页面。"""
    from uuid import uuid4

    from config import GITHUB_CLIENT_ID, GITHUB_REDIRECT_URI

    if not GITHUB_CLIENT_ID:
        raise HTTPException(status_code=501, detail="GitHub OAuth 未配置（请在 .env 中设置 GITHUB_CLIENT_ID）")
    state = uuid4().hex[:16]
    url = github_get_auth_url(GITHUB_CLIENT_ID, GITHUB_REDIRECT_URI, state)
    return RedirectResponse(url)


@app.get("/auth/github/callback")
async def github_callback_endpoint(code: str = "", state: str = ""):
    """GitHub 回调：code → token → userinfo → 创建/登录用户 → 返回 JWT。"""
    from config import GITHUB_CLIENT_ID, GITHUB_CLIENT_SECRET

    if not code:
        raise HTTPException(status_code=400, detail="缺少授权码")
    # 1. code → access token
    access_token = github_exchange_code(code, GITHUB_CLIENT_ID, GITHUB_CLIENT_SECRET)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub 授权失败")
    # 2. access token → user info
    user_info = github_get_user(access_token)
    if not user_info:
        raise HTTPException(status_code=401, detail="获取 GitHub 用户信息失败")
    # 3. 登录/创建用户
    ok, result = github_login(
        user_info["github_id"],
        user_info["username"],
        user_info["email"],
        user_info["display_name"],
        user_info["avatar_url"],
    )
    if not ok:
        raise HTTPException(status_code=500, detail=result)
    # 4. 重定向到前端，token 通过 URL 传递
    frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173")
    return RedirectResponse(f"{frontend_url}?github_token={result}")


# ========== 用户中心接口 ==========

@app.get("/user/profile", response_model=UserProfileResponse)
async def get_profile(user_id: int = Depends(get_current_user)):
    """获取当前用户信息"""
    info = auth_get_user_info(user_id)
    if info is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    return UserProfileResponse(**info)


@app.put("/user/profile", response_model=dict)
async def update_profile(request: UpdateProfileRequest, user_id: int = Depends(get_current_user)):
    """修改显示名称"""
    if not request.display_name.strip():
        raise HTTPException(status_code=400, detail="显示名称不能为空")
    ok = auth_update_display_name(user_id, request.display_name.strip())
    if not ok:
        raise HTTPException(status_code=500, detail="修改失败")
    return {"success": True, "message": "名称已更新"}


@app.put("/user/password", response_model=dict)
async def update_password(request: UpdatePasswordRequest, user_id: int = Depends(get_current_user)):
    """修改密码"""
    if len(request.new_password) < 6:
        raise HTTPException(status_code=400, detail="新密码至少 6 位")
    ok, msg = auth_update_password(user_id, request.old_password, request.new_password)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg}


# ========== 用户级 LLM 密钥（前端切换器用） ==========

@app.get("/user/llm-keys")
async def list_user_llm_keys(user_id: int = Depends(get_current_user)):
    """获取当前用户已配置的模型密钥（脱敏，不返回真实 key）"""
    keys = memory.get_user_llm_keys(user_id)
    configured = [k["provider"] for k in keys]
    return {"keys": keys, "configured_providers": configured}


@app.put("/user/llm-keys")
async def save_user_llm_key(request: LLMKeyRequest, user_id: int = Depends(get_current_user)):
    """保存（更新）某模型的用户级密钥"""
    ok = memory.set_user_llm_key(
        user_id, request.provider, request.api_key, request.base_url or "", request.model or ""
    )
    if not ok:
        raise HTTPException(status_code=400, detail="provider 非法或未提供 api_key")
    return {"success": True, "provider": request.provider}


@app.delete("/user/llm-keys/{provider}")
async def delete_user_llm_key_endpoint(provider: str, user_id: int = Depends(get_current_user)):
    """删除某模型的用户级密钥"""
    ok = memory.delete_user_llm_key(user_id, provider)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该模型配置")
    return {"success": True, "provider": provider}


@app.get("/models")
async def list_models(user_id: int = Depends(get_current_user)):
    """返回所有模型及其配置状态：全局 available（.env 是否配 key）+ 用户已配，
    合并为 effective（true=真正用该模型，false=将静默回退 DeepSeek 兜底）。"""
    try:
        user_keys = memory.get_user_llm_keys(user_id)
        user_configured = {k["provider"] for k in user_keys}
    except Exception:
        user_configured = set()
    models = get_available_models()  # [{id,label,role,available}]
    result = []
    for m in models:
        uc = m["id"] in user_configured
        g_available = bool(m.get("available", False))
        result.append({
            "id": m["id"],
            "available": g_available,         # 全局 .env 是否配了 key
            "user_configured": uc,            # 该用户是否在前端填了自己的 key
            "effective": g_available or uc,   # 真正可用（不兜底）
        })
    return {
        "models": result,
        # 服务端默认 provider（前端启动时据此设置默认选中项，避免前后端默认值不一致）
        "default_provider": get_default_provider(),
        # 各厂商可用型号目录 + 默认型号（前端渲染「型号」下拉）
        "model_catalog": {k: [{"id": mid, "desc": desc} for mid, desc in items] for k, items in MODEL_CATALOG.items()},
        "default_models": {k: v["default_model"] for k, v in MODEL_PRESETS.items()},
    }


# ========== MBTI 性格测试接口 ==========

@app.get("/mbti/questions")
async def mbti_questions(user_id: int = Depends(get_current_user)):
    """返回 MBTI 测试题库（32 道选择题，不含答案逻辑）"""
    from mbti import get_questions
    questions = get_questions()
    return {"questions": questions, "total": len(questions)}


@app.post("/mbti/analyze")
async def mbti_analyze(request: MBTIAnalyzeRequest, user_id: int = Depends(get_current_user)):
    """提交答案 → 计算 MBTI 类型 + LLM 分析理想岗位适配差异"""
    from mbti import analyze_fit_async, compute_mbti, get_questions

    ideal_role = request.ideal_role.strip()
    if not ideal_role:
        raise HTTPException(status_code=400, detail="请先输入理想岗位")
    total = len(get_questions())
    if not request.answers or len(request.answers) != total:
        raise HTTPException(status_code=400, detail=f"请完成全部 {total} 道题")

    mbti, scores = compute_mbti(request.answers)
    analysis = await analyze_fit_async(mbti, ideal_role)
    # 存档本次结果（供历史对比）
    try:
        memory.save_mbti_result(user_id, mbti, ideal_role, scores)
    except Exception as e:
        logger.warning("MBTI 结果存档失败: %s", e)
    return {
        "mbti": mbti,
        "scores": scores,
        "analysis": analysis,
    }


@app.get("/mbti/history")
async def mbti_history(user_id: int = Depends(get_current_user)):
    """返回用户的 MBTI 测试历史（最新在前），用于观察类型稳定性。"""
    history = memory.get_mbti_history(user_id)
    return {
        "history": history,
        "total": len(history),
    }


@app.post("/mbti/export")
async def mbti_export(request: MBTIExportRequest, user_id: int = Depends(get_current_user)):
    """把当前 MBTI 结果（含历史对比）写成「我的 MBTI 档案.md」存入 Obsidian。"""
    from datetime import datetime

    from tools.obsidian import save_note_to_vault

    history = memory.get_mbti_history(user_id)
    lines = [
        "# 我的 MBTI 档案",
        "",
        f"> 最近更新：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 共测试 {len(history)} 次",
        "",
        "## 最新结果",
        "",
        f"- **类型**：{request.mbti}",
    ]
    if request.ideal_role:
        lines.append(f"- **理想岗位**：{request.ideal_role}")
    if request.scores:
        detail = " ".join(f"{k}{v}" for k, v in request.scores.items())
        lines.append(f"- **各维度得分**：{detail}")
    if request.analysis:
        lines.append("")
        lines.append("### 岗位适配分析")
        lines.append("")
        lines.append(request.analysis)

    if history:
        lines.append("")
        lines.append("## 历史记录")
        lines.append("")
        lines.append("| 时间 | 类型 | 理想岗位 |")
        lines.append("|------|------|---------|")
        for h in history:
            lines.append(f"| {h['created_at'][:16]} | {h['mbti']} | {h['ideal_role'] or '-'} |")

    content = "\n".join(lines)
    result = save_note_to_vault("我的 MBTI 档案.md", content)
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return {"ok": True, "path": result["path"]}


# ========== 模拟面试记录归档接口 ==========

@app.post("/interview/save")
async def interview_save(request: InterviewSaveRequest, user_id: int = Depends(get_current_user)):
    """把一次模拟面试的对话整理成记录，写入 Obsidian（模拟面试/面试记录/日期.md）。"""
    from interview import save_interview_record_async

    # 校验 session 归属：只能归档自己的会话
    if auth_get_session_history(user_id, request.session_id) is None:
        raise HTTPException(status_code=403, detail="无权访问该会话")

    result = await save_interview_record_async(request.session_id, memory)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "保存失败"))
    return result


@app.post("/interview/weakness")
async def interview_weakness(user_id: int = Depends(get_current_user)):
    """分析所有面试记录，生成「薄弱点画像」写入 Obsidian（模拟面试/薄弱点画像.md）。"""
    from interview import build_weakness_profile_async

    result = await build_weakness_profile_async()
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "生成失败"))
    return result


@app.post("/interview/finish")
async def interview_finish(request: InterviewSaveRequest, user_id: int = Depends(get_current_user)):
    """结束一次模拟面试：保存记录（含薄弱点分析）到 Obsidian。

    幂等设计：重复调用只追加新记录块；同一 session 可安全多次触发。
    """
    from interview import save_interview_record_with_weakness_async

    # 校验 session 归属：只能归档自己的会话
    if auth_get_session_history(user_id, request.session_id) is None:
        raise HTTPException(status_code=403, detail="无权访问该会话")

    result = await save_interview_record_with_weakness_async(request.session_id, memory)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "保存失败"))
    return result


# ========== 笔记快捷保存接口 ==========

@app.post("/notes/save")
async def notes_save(request: NoteSaveRequest, user_id: int = Depends(get_current_user)):
    """把一段内容（如助手回复）快捷保存为 Obsidian 笔记。

    默认存到「工作台笔记/」，可通过 folder 指定 vault 内相对目录（支持多级，如「学习/Python」）。
    """
    import re
    from datetime import datetime

    from tools.obsidian import save_note_to_vault

    content = request.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="内容为空，无法保存")

    title = request.title.strip()
    if not title:
        # 自动生成标题：取内容前 20 字，去掉换行和非法文件名字符
        title = re.sub(r'[\\/:*?"<>|\n\r]+', " ", content[:20]).strip() or "未命名"
    else:
        title = re.sub(r'[\\/:*?"<>|\n\r]+', " ", title).strip()

    # 目录逐段消毒：允许中文/子目录（a/b），禁掉非法字符；显式拒绝「..」防路径逃逸
    # （save_note_to_vault 内部还有 vault 内路径校验兜底，这里先给出可读的 400）
    folder = (request.folder or "").strip().strip("/") or "工作台笔记"
    raw_segments = folder.split("/")
    if any(seg in ("..", ".") for seg in raw_segments):
        raise HTTPException(status_code=400, detail="目录不能包含路径跳转（. 或 ..）")
    segments = [re.sub(r'[\\/:*?"<>|\n\r]+', " ", seg).strip() for seg in raw_segments]
    segments = [seg for seg in segments if seg]
    if not segments:
        raise HTTPException(status_code=400, detail="目录不合法")
    folder = "/".join(segments)

    result = save_note_to_vault(f"{folder}/{title}", content)
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return {
        "ok": True,
        "title": title,
        "folder": folder,
        "path": result["path"],
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


@app.post("/notes/save-session")
async def notes_save_session(request: SessionSaveRequest, user_id: int = Depends(get_current_user)):
    """把整个会话保存为 Obsidian 笔记（工作台笔记/会话存档）。

    内容为完整问答回顾 Markdown，标题取自会话 label，文件放入
    `工作台笔记/会话存档/` 目录。
    """
    import re
    from datetime import datetime

    from tools.obsidian import save_note_to_vault

    # 1. 校验归属 + 取会话信息
    sessions = memory.get_user_sessions(user_id)
    target = next((s for s in sessions if s["session_id"] == request.session_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")

    # 2. 取完整消息（正序）
    messages = memory.get_session_messages(request.session_id, limit=200)
    if not messages:
        raise HTTPException(status_code=400, detail="会话无内容，无法保存")

    # 3. 组装 Markdown：标题 + 元信息 + 问答列表
    label = (target.get("label") or "").strip() or "未命名会话"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"# {label}\n", f"> 会话存档 · {now} · 共 {len(messages)} 条\n"]
    for m in messages:
        role_label = "🤖 AI" if m.get("role") == "assistant" else "🙋 我"
        content = (m.get("content") or "").strip()
        if not content:
            continue
        parts.append(f"\n### {role_label}\n\n{content}\n")
    content_md = "\n".join(parts)

    # 4. 文件名：标题 + 时间，去除非法字符
    safe_label = re.sub(r'[\\/:*?"<>|\n\r]+', " ", label).strip() or "未命名"
    filename = f"会话存档/{safe_label} {datetime.now().strftime('%Y%m%d-%H%M')}"

    result = save_note_to_vault(f"工作台笔记/{filename}", content_md)
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return {
        "ok": True,
        "session_id": request.session_id,
        "title": label,
        "path": result["path"],
        "saved_at": now,
        "msg_count": len(messages),
    }


# ========== 数据看板接口 ==========

@app.get("/dashboard/stats")
async def dashboard_stats(user_id: int = Depends(get_current_user)):
    """返回使用数据看板统计。"""
    from dashboard import get_stats
    return get_stats(memory, user_id)


# ========== 会话管理接口 ==========

@app.get("/user/sessions")
async def list_sessions(user_id: int = Depends(get_current_user)):
    """获取用户的所有会话"""
    sessions = auth_get_sessions(user_id)
    return {"sessions": sessions}


@app.post("/user/sessions")
async def create_session(user_id: int = Depends(get_current_user)):
    """创建新会话"""
    session_id = auth_create_session(user_id)
    return {"session_id": session_id, "label": "新对话", "msg_count": 0}


@app.delete("/user/sessions/{session_id}")
async def delete_session(session_id: str, user_id: int = Depends(get_current_user)):
    """删除会话（验证归属，防越权删除他人会话）"""
    ok = auth_delete_session(user_id, session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
    return {"success": True, "session_id": session_id}


@app.patch("/user/sessions/{session_id}")
async def update_session(session_id: str, request: SessionUpdateRequest,
                         user_id: int = Depends(get_current_user)):
    """修改会话标题（验证归属）"""
    label = (request.label or "").strip()
    if not label:
        raise HTTPException(status_code=400, detail="标题不能为空")
    ok = memory.update_session_label(user_id, session_id, label)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
    return {"ok": True, "session_id": session_id, "label": label}


@app.get("/user/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, limit: int = 200, user_id: int = Depends(get_current_user)):
    """获取指定会话的历史消息（已验证归属，防越权）。

    每条消息带 id（前端点赞/点踩定位用）与 rating（该用户已提交的反馈，未评价为 null）。
    """
    history = auth_get_session_history(user_id, session_id, limit=limit)
    if history is None:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
    feedback = memory.get_feedback_by_session(session_id)
    messages = [
        {**m, "rating": feedback.get(m["id"])}
        for m in memory.load_history_with_ids(session_id, limit=limit)
    ]
    return {"session_id": session_id, "messages": messages}


@app.get("/")
async def root():
    """服务状态 + Obsidian vault 概况"""
    from config import OBSIDIAN_VAULT_DIR
    from knowledge.pipeline import get_vault_metadata
    meta = get_vault_metadata()
    base = {
        "message": "后端面经 RAG Agent 服务运行中",
        "docs": "/docs",
        "status": "active",
    }
    if meta.get("configured"):
        base["obsidian"] = {
            "vault": OBSIDIAN_VAULT_DIR,
            "notes": meta.get("note_count", 0),
            "folders": meta.get("folders", []),
        }
    else:
        base["obsidian"] = {"configured": False, "hint": "在 .env 中设置 OBSIDIAN_VAULT_DIR 即可接入笔记库"}
    return base


# ═══════════════════════════════════════════
#  可观测性端点
# ═══════════════════════════════════════════

@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint():
    """Prometheus 抓取端点（text/plain; version=0.0.4）。

    只暴露进程/HTTP/LLM/检索指标，**不含任何用户数据**（无 session_id、
    无提问内容），因此可公网抓取；生产部署仍建议在网关层限制来源 IP。
    """
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@app.get("/health/live")
async def liveness_check():
    """存活探针：只证明「进程还能响应」，不碰数据库/向量库/模型，毫秒级返回。

    给 Docker healthcheck、K8s livenessProbe 用。
    为什么必须单独拆：原 /health 走 get_vector_store()，会加载 BGE 模型（实测 28s），
    而 compose 里 timeout 只有 5s —— 容器永远被判定 unhealthy 并反复重启。
    """
    return {"status": "alive"}


def _check_chroma_light() -> bool | str:
    """轻量检查 Chroma 持久化文件是否可读（不实例化 client、不加载 embedding 模型）。"""
    import sqlite3

    db_file = Path(kb_config.VECTOR_DB_DIR) / "chroma.sqlite3"
    if not db_file.exists():
        return f"{db_file} 不存在"
    try:
        conn = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            conn.execute("SELECT count(*) FROM collections").fetchone()
        finally:
            conn.close()
        return True
    except Exception as e:
        return str(e)


@app.get("/health")
async def health_check(deep: bool = False):
    """就绪探针：检查数据库与向量库是否可用。

    两档，避免「健康检查把服务拖慢」：
    - 默认（deep=false）：数据库 SELECT 1 + Chroma 文件可读，毫秒级，给编排系统用；
    - `?deep=true`：真正打开 collection 计数，会加载 embedding 模型（约 28s），
      仅人工排障时用。
    """
    checks = {"database": False, "chroma": False}
    try:
        conn = memory._connect()
        conn.execute("SELECT 1")
        conn.close()
        checks["database"] = True
    except Exception as e:
        checks["database"] = str(e)

    if deep:
        try:
            from knowledge.vector_store import get_vector_store
            store = get_vector_store("obsidian")
            store.count()
            checks["chroma"] = True
        except Exception as e:
            checks["chroma"] = str(e)
    else:
        checks["chroma"] = _check_chroma_light()

    all_ok = checks["database"] is True and checks["chroma"] is True
    return {
        "status": "healthy" if all_ok else "degraded",
        "checks": checks,
        "version": "1.0.0",
    }


# ═══════════════════════════════════════════
#  聊天接口（Agent）
# ═══════════════════════════════════════════

_DEFAULT_LABELS = {"", "default", "新对话"}


def _is_default_label(label: str) -> bool:
    """会话标题是否仍是默认值（未起标题，需要智能总结）"""
    return (label or "").strip() in _DEFAULT_LABELS


async def _auto_title_session(session_id: str, user_id: int, first_message: str):
    """首轮对话后异步为会话生成智能标题（fire-and-forget）。

    用 LLM 把首条用户消息总结为 4-8 字标题；失败/异常时降级取消息前 12 字。
    不阻塞 /chat 响应。
    """
    title = (first_message or "").strip()[:12] or "新对话"
    try:
        from chatbot.chatbot import chat as llm_chat
        resp = llm_chat(
            [{
                "role": "user",
                "content": (
                    f"为这段对话取一个 4-8 个字的简短标题，只输出标题本身，"
                    f"不要引号、不要解释、不要标点结尾：\n{first_message[:100]}"
                ),
            }],
            tools=None,
            tool_choice="none",
        )
        candidate = (resp.choices[0].message.content or "").strip().strip('"\'“”')
        candidate = re.sub(r"[\\/:*?\"<>|\n\r]+", " ", candidate).strip()
        if candidate and len(candidate) <= 30:
            title = candidate
    except Exception as e:
        logger.warning("智能标题生成失败，降级用消息前 12 字: %s", e)
    try:
        memory.update_session_label(user_id, session_id, title)
    except Exception as e:
        logger.warning("会话标题更新失败: %s", e)


def _resolve_chat_session_id(raw_session_id: str, user_id: int) -> str:
    """解析并校验聊天会话归属：空 → 用户默认会话；不存在/非本人 → 404。

    /chat 与 /chat/stream 是唯一能把消息写进会话历史的入口，
    必须与 GET /user/sessions/{id}/messages 用同一标准校验归属。
    此前缺这层校验：任何登录用户拿他人 session_id 调 /chat 即可向其
    会话写消息，且 Agent 重建上下文会加载他人历史/摘要（跨用户读写泄露）。
    """
    sid = (raw_session_id or "").strip()
    if not sid:
        sid = get_default_session(user_id) or f"u{user_id}_default"
    if auth_get_session_history(user_id, sid) is None:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
    return sid


def _translate_agent_error(exc: Exception) -> HTTPException:
    """把 LLM 供应商异常翻译成稳定的 HTTP 语义。

    为什么要单独翻译：原先把 SDK 异常原样塞进 500 的 detail，
    前端只能看到一串「Error code: 429 ...」——既暴露内部实现，
    又让「限流（可重试）」和「代码 bug（不可重试）」无法区分。
    503/504 都是可重试语义，前端可据此提示用户稍后再试。
    """
    from openai import APITimeoutError, RateLimitError

    if isinstance(exc, RateLimitError):
        return HTTPException(status_code=503, detail="模型服务繁忙（触发限流），请稍后重试")
    if isinstance(exc, APITimeoutError):
        return HTTPException(status_code=504, detail="模型响应超时，请稍后重试")
    # 通用异常不回显 str(exc)：上游报错可能含厂商细节（如 GLM 错误码原文），
    # 只进服务端日志；与全局异常处理器的脱敏口径保持一致
    logger.error("Agent 执行失败（详情只进日志）: %s", exc, exc_info=True)
    return HTTPException(status_code=500, detail="Agent 处理失败，请稍后重试")


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, user_id: int = Depends(get_current_user)):
    # 校验会话归属（空 session_id 解析为用户默认会话），防跨用户读写
    session_id = _resolve_chat_session_id(request.session_id, user_id)
    try:
        agent = get_agent(session_id)
        # 全链路异步执行（Agent.arun）：不阻塞事件循环，并发能力显著提升
        reply = await agent.arun(request.message, model_provider=request.model_provider,
                                 user_id=user_id, mode=request.mode,
                                 thinking=request.thinking, model_name=request.model)
        # 首轮对话后异步生成智能标题（fire-and-forget，不阻塞响应）
        if _is_default_label(memory.get_session_label(user_id, session_id)):
            asyncio.create_task(_auto_title_session(session_id, user_id, request.message))
        return ChatResponse(
            reply=reply,
            session_id=session_id,
            model_provider=request.model_provider,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _translate_agent_error(e) from e


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest, user_id: int = Depends(get_current_user)):
    """流式聊天接口（SSE），打字机效果（异步全链路）"""
    # 与 /chat 同标准校验会话归属（SSE 里再抛 HTTPException 不会变成响应码，必须在建流前完成）
    session_id = _resolve_chat_session_id(request.session_id, user_id)
    agent = get_agent(session_id)

    async def event_generator():
        try:
            async for event in agent.arun_stream(request.message, model_provider=request.model_provider,
                                                 user_id=user_id, mode=request.mode,
                                                 thinking=request.thinking, model_name=request.model):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:
            # 流式同样走翻译层：不把 SDK 原始报错直接推给前端
            yield f"data: {json.dumps({'type': 'error', 'content': _translate_agent_error(e).detail}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/feedback")
async def chat_feedback(request: FeedbackRequest, user_id: int = Depends(get_current_user)):
    """消息点赞/点踩（一线反馈回流；一条消息一条反馈，重复提交视为改评）"""
    if request.rating not in ("up", "down"):
        raise HTTPException(status_code=400, detail="rating 只支持 up / down")
    # 会话归属校验（与历史消息接口同标准，防跨用户/跨会话写反馈）
    if auth_get_session_history(user_id, request.session_id, limit=1) is None:
        raise HTTPException(status_code=404, detail="会话不存在或不属于当前用户")
    ok = memory.save_message_feedback(user_id, request.session_id, request.message_id, request.rating)
    if not ok:
        raise HTTPException(status_code=404, detail="消息不存在")
    return {"ok": True, "message_id": request.message_id, "rating": request.rating}


# ═══════════════════════════════════════════
#  知识库管理接口
# ═══════════════════════════════════════════

# 上传目录与索引器（knowledge/pipeline.index_documents）同源：都读 KNOWLEDGE_DOCS_DIR。
# 此前写死相对路径 knowledge/docs，配置指向别处时会出现「上传成功但索引不到」
UPLOAD_DIR = Path(kb_config.DOCS_DIR)
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


@app.post("/knowledge/upload")
async def upload_document(file: UploadFile = File(...), user_id: int = Depends(get_current_user)):
    """上传文档到知识库（PDF/TXT/MD）

    安全约束：文件名只认 basename 且拒绝携带路径分隔符（防路径穿越写出上传目录）；
    内容按块落盘累计校验，超上限返回 413（防无限制写入打满磁盘）。
    """
    raw_name = file.filename or ""
    filename = Path(raw_name).name
    if not filename or filename in (".", "..") or "/" in raw_name or "\\" in raw_name:
        raise HTTPException(status_code=400, detail="文件名不合法")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {suffix}，仅支持 {', '.join(ALLOWED_EXTENSIONS)}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / filename
    # 兜底校验：resolve 后必须仍在上传目录内（防符号链接等意外路径逃逸）
    if not file_path.resolve().is_relative_to(UPLOAD_DIR.resolve()):
        raise HTTPException(status_code=400, detail="文件名不合法")

    max_bytes = kb_config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    try:
        with open(file_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小上限 {kb_config.MAX_UPLOAD_MB}MB",
                    )
                buffer.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)  # 半截文件不留盘
        raise
    except Exception as e:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"文件保存失败: {str(e)}") from e

    # 登记表落账：status=pending（索引同步后置为 indexed），上传者不随重索引丢失
    try:
        doc_id = DocRegistry().record_upload(filename, uploader=user_id, size_bytes=size)
    except Exception as e:
        logger.warning("文档登记失败（不影响上传）: %s", e)
        doc_id = None

    return {
        "status": "success",
        "filename": filename,
        "doc_id": doc_id,
        "path": str(file_path),
        "size": size,
        "message": f"文件 {filename} 已上传，请调用 /knowledge/index 进行索引",
    }


@app.get("/knowledge/documents")
async def list_knowledge_documents(user_id: int = Depends(get_current_user)):
    """列出知识库文档（登记表：doc_id / 来源 / 状态 / 切片数 / 上传者）"""
    documents = DocRegistry().list_documents()
    for d in documents:
        if d.get("uploader"):
            info = auth_get_user_info(d["uploader"])
            d["uploader_name"] = (info or {}).get("username")
        else:
            d["uploader_name"] = None
    return {"documents": documents}


@app.delete("/knowledge/documents/{doc_id}")
async def delete_knowledge_document(doc_id: str, user_id: int = Depends(get_current_user)):
    """删除单份文档：磁盘文件 + 向量切片 + 登记行 三方一并清理。

    登记表是账本，向量库是事实来源——即使登记行缺失，仍按 doc_id 清理向量残留。
    """
    # chromadb / BM25 为重模块，与既有端点一致保持延迟导入
    from knowledge.pipeline import invalidate_retrieval_caches
    from knowledge.vector_store import get_vector_store

    registry = DocRegistry()
    record = registry.get(doc_id)

    # 删向量切片（含登记缺失但有残留的情况）
    store = get_vector_store()
    existing = store.get(include=["metadatas"]) or {}
    stale_ids = [
        _id for _id, meta in zip(existing.get("ids", []) or [],
                                 existing.get("metadatas", []) or [], strict=False)
        if meta.get("doc_id") == doc_id
    ]
    if stale_ids:
        store.delete(stale_ids)
        invalidate_retrieval_caches(kb_config.COLLECTION_NAME)

    if record is None:
        if stale_ids:
            logger.warning("删除了未登记文档 %s 的 %d 条向量残留", doc_id, len(stale_ids))
            return {"ok": True, "doc_id": doc_id, "deleted_chunks": len(stale_ids),
                    "file_deleted": False, "message": "登记行不存在，仅清理向量残留"}
        raise HTTPException(status_code=404, detail="文档不存在")

    # 删磁盘文件（防穿越：解析后必须仍在文档目录内）
    file_path = (Path(kb_config.DOCS_DIR) / record["filename"]).resolve()
    file_deleted = False
    if file_path.is_relative_to(Path(kb_config.DOCS_DIR).resolve()) and file_path.exists():
        file_path.unlink()
        file_deleted = True

    registry.delete(doc_id)
    return {
        "ok": True,
        "doc_id": doc_id,
        "deleted_chunks": len(stale_ids),
        "file_deleted": file_deleted,
        "message": f"文档 {record['filename']} 已删除"
                   + ("（文件不在磁盘，仅清理了索引）" if not file_deleted else ""),
    }


@app.post("/knowledge/index")
async def index_knowledge(user_id: int = Depends(get_current_user)):
    """索引 knowledge/docs/ 下的所有文档到向量库"""
    try:
        count = index_documents()
        return {
            "status": "success",
            "indexed_chunks": count,
            "message": f"索引完成，{count} 个切片已入库",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"索引失败: {str(e)}") from e


@app.post("/knowledge/query", response_model=KnowledgeQueryResponse)
async def query_knowledge(request: KnowledgeQueryRequest, user_id: int = Depends(get_current_user)):
    """基于知识库生成回答"""
    try:
        answer = rag_query(request.question)
        return KnowledgeQueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}") from e


# ========== Obsidian 知识库接口（独立 collection，排除隐私文件）==========

@app.post("/obsidian/index")
async def index_obsidian_endpoint(force: bool = False, user_id: int = Depends(get_current_user)):
    """增量索引 Obsidian vault 到独立向量集合（自动排除 OBSIDIAN_EXCLUDE 清单中的隐私文件）。

    - force=false：仅处理新增/变更/删除的文件（按 mtime 判断），效率高。
    - force=true：清空后全量重建（vault 大改后使用）。
    """
    try:
        result = index_obsidian(force=force)
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        return {
            "status": "success",
            "result": result,
            "message": "Obsidian 索引完成：{} 文件 / {} 切片".format(
                result.get("indexed_files", 0), result.get("chunks", 0)
            ),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"索引失败: {str(e)}") from e


@app.get("/obsidian/status")
async def obsidian_status(user_id: int = Depends(get_current_user)):
    """查看 Obsidian 索引状态：vault 路径、排除清单、已索引切片数。"""
    from config import OBSIDIAN_COLLECTION, OBSIDIAN_EXCLUDE, OBSIDIAN_VAULT_DIR
    from knowledge.vector_store import get_vector_store

    try:
        store = get_vector_store(OBSIDIAN_COLLECTION)
        count = store.count()
    except Exception:
        count = -1
    return {
        "vault_dir": OBSIDIAN_VAULT_DIR,
        "collection": OBSIDIAN_COLLECTION,
        "excluded": OBSIDIAN_EXCLUDE,
        "indexed_chunks": count,
        "configured": bool(OBSIDIAN_VAULT_DIR),
    }


# ═══════════════════════════════════════════
#  生产模式：托管前端静态文件（仅当 frontend/dist/ 存在时）
# ═══════════════════════════════════════════

_FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        """SPA fallback：非 API 路径返回前端 index.html"""
        file_path = _FRONTEND_DIST / full_path
        if full_path and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(_FRONTEND_DIST / "index.html")
    logger.info("前端静态文件已挂载: %s", _FRONTEND_DIST)


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
