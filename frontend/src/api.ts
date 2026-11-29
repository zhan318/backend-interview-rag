/**
 * 统一 API 请求工具：fetch + 超时 + 错误分类。
 * 所有接口请求都走这里，避免"fetch 永久 pending / catch 静默吞错"。
 */

const DEFAULT_TIMEOUT = 8000

/**
 * 聊天类接口（/chat）专用超时。
 * 一轮 LLM 对话常态就要 10–30s：后端 LLM_TIMEOUT=60s × 最多 2 次尝试、
 * ReAct 最多 5 轮工具循环，服务重启后首次请求还有嵌入模型冷加载（约 28s）。
 * 8s 的通用超时会把所有正常对话拦死在「请求超时，请重试」。
 */
export const CHAT_TIMEOUT = 180000

/** 统一 API 错误：带 HTTP 状态码（网络/超时错误 status 为 undefined） */
export class ApiError extends Error {
  status?: number

  constructor(message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/**
 * 带超时的 fetch 封装。
 * - 超时/网络错误抛 ApiError（调用方 catch 后必须给用户提示，不再静默）
 * - 返回原始 Response，调用方自行处理 res.ok / res.json()
 */
export async function apiFetch(
  url: string,
  options: RequestInit = {},
  timeout: number = DEFAULT_TIMEOUT,
): Promise<Response> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeout)
  try {
    return await fetch(url, { ...options, signal: controller.signal })
  } catch (e: any) {
    if (e?.name === 'AbortError') {
      throw new ApiError('请求超时，请重试')
    }
    throw new ApiError(e?.message || '网络错误，请检查连接')
  } finally {
    clearTimeout(timer)
  }
}

/** /chat/stream 的 SSE 事件体（后端只发 type/content 两个字段） */
export interface StreamEvent {
  type: 'token' | 'done' | 'error'
  content: string
}

/**
 * SSE 流式请求（专用于 POST /chat/stream）。
 * - POST 的 SSE 不能用 EventSource（只支持 GET），用 fetch + ReadableStream 手动解析
 * - 不设整体超时：长回答会被固定超时误杀，改用「空闲超时」——每收到数据就重置计时，
 *   后端 LLM 超时（60s）会主动发 error 事件，正常情况不会触发
 * - 外部 signal（停止生成按钮）与空闲超时共用一个 AbortController
 */
export async function streamChat(
  url: string,
  body: unknown,
  headers: Record<string, string>,
  onEvent: (ev: StreamEvent) => void,
  signal?: AbortSignal,
  idleTimeoutMs: number = CHAT_TIMEOUT,
): Promise<void> {
  const controller = new AbortController()
  const onExternalAbort = () => controller.abort()
  if (signal) {
    if (signal.aborted) controller.abort()
    else signal.addEventListener('abort', onExternalAbort)
  }
  let timer = setTimeout(() => controller.abort(), idleTimeoutMs)
  const resetIdle = () => {
    clearTimeout(timer)
    timer = setTimeout(() => controller.abort(), idleTimeoutMs)
  }

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    if (!res.ok) {
      let detail = `请求失败: HTTP ${res.status}`
      try {
        const data = await res.json()
        if (data?.detail) detail = String(data.detail)
      } catch { /* 响应体不是 JSON，用状态码兜底 */ }
      throw new ApiError(detail, res.status)
    }
    if (!res.body) throw new ApiError('当前浏览器不支持流式响应')

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buf = ''
    const dispatch = (raw: string) => {
      // 一个 SSE 事件可能有多行，只取 data: 行（后端固定 data: {json}\n\n 格式）
      for (const line of raw.split('\n')) {
        if (!line.startsWith('data:')) continue
        const payload = line.slice(5).trim()
        if (!payload || payload === '[DONE]') continue
        try {
          onEvent(JSON.parse(payload) as StreamEvent)
        } catch {
          // 单个坏事件不中断整条流
          console.warn('忽略无法解析的 SSE 事件:', payload)
        }
      }
    }

    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      resetIdle()
      buf += decoder.decode(value, { stream: true })
      // SSE 事件以空行分隔；末尾可能是不完整事件，留在 buffer 等下一个 chunk
      const parts = buf.split('\n\n')
      buf = parts.pop() || ''
      for (const part of parts) dispatch(part)
    }
    // 流正常结束后处理残余 buffer（后端以 \n\n 结尾，理论上为空，防御性处理）
    if (buf) dispatch(buf)
  } catch (e: any) {
    if (e?.name === 'AbortError') {
      // 外部 signal 触发 = 用户主动停止；否则是空闲超时
      if (signal?.aborted) throw new ApiError('已停止生成')
      throw new ApiError('连接超时，请重试')
    }
    throw new ApiError(e?.message || '网络错误，请检查连接', e?.status)
  } finally {
    clearTimeout(timer)
    if (signal) signal.removeEventListener('abort', onExternalAbort)
  }
}
