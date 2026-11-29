import { useMemo } from 'react'
import MarkdownIt from 'markdown-it'
import DOMPurify from 'dompurify'

// markdown-it 实例（模块级单例，避免每次渲染重建）
const md = new MarkdownIt({
  html: false,        // 不渲染原始 HTML（第一道安全闸）
  linkify: true,      // 自动识别 URL 生成链接
  breaks: true,       // 换行即 <br>
  typographer: true,  // 智能标点
}).enable(['table', 'strikethrough']) // GFM：表格 + 删除线

/**
 * 把渲染后 HTML 里的引用角标 [n] 替换成上标小徽章（.cite-badge，样式见 index.css）。
 * 角标保持模型输出的原位（跟在被引内容/句尾后面），只改视觉形态，不重排位置。
 * <pre>/<code> 内的 [n] 是代码原文，不替换。
 * 误伤分析：markdown 链接语法 [t](u) 渲染后不留字面 [n]，能匹配到的只剩纯文本角标。
 */
function decorateCitations(html: string): string {
  const parts = html.split(/(<pre[\s\S]*?<\/pre>|<code[\s\S]*?<\/code>)/g)
  return parts
    .map((part, i) =>
      i % 2 === 1
        ? part
        : part.replace(/\[(\d{1,3})\]/g, (_, n) => `<sup class="cite-badge">${n}</sup>`)
    )
    .join('')
}

/** 渲染 markdown → 安全 HTML（markdown-it + DOMPurify 双层过滤） */
export function renderMarkdown(src: string): string {
  // DOMPurify 过滤 javascript: 等危险协议/脚本，第二道安全闸
  // 角标装饰放在消毒之后：只追加自产的 <sup> 标签，无需再消毒
  const safe = DOMPurify.sanitize(md.render(src || ''), { USE_PROFILES: { html: true } })
  return decorateCitations(safe)
}

interface MarkdownProps {
  content: string
  className?: string
}

/**
 * Markdown 渲染组件（替换 react-markdown）。
 * 用 dangerouslySetInnerHTML 直出 HTML，无组件树层级、无 unmount 副作用，
 * 规避 react-markdown 在 React 19 + StrictMode 下的 removeChild 崩溃。
 */
export default function Markdown({ content, className }: MarkdownProps) {
  const html = useMemo(() => renderMarkdown(content), [content])
  return <div className={className} dangerouslySetInnerHTML={{ __html: html }} />
}
