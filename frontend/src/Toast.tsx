interface ToastProps {
  message: string
}

/**
 * 全局 Toast 提示（fixed 定位，任何页面都能显示）。
 * 挂载方式：每个页面分支最外层渲染 <Toast message={toast} />
 * 长消息（如保存路径）自动换行，不溢出屏幕。
 */
export default function Toast({ message }: ToastProps) {
  if (!message) return null
  return (
    <div className="fixed top-16 left-1/2 -translate-x-1/2 z-[999] max-w-[80vw] whitespace-pre-wrap break-all text-left text-sm px-4 py-2 rounded-xl shadow-lg bg-gray-900/90 dark:bg-gray-100/90 text-white dark:text-gray-900 backdrop-blur">
      {message}
    </div>
  )
}
