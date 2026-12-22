import { useEffect, useState, type ReactNode } from 'react'

export function Notice({ children, error = false, retry, dismiss }: {
  children: ReactNode; error?: boolean; retry?: () => void; dismiss?: () => void
}) {
  return <div role={error ? 'alert' : 'status'}
    className={'flex flex-wrap items-center gap-2 rounded-xl border px-4 py-3 text-sm wrap-anywhere ' +
      (error ? 'border-red-200 bg-red-50 text-red-700' : 'border-emerald-200 bg-emerald-50 text-emerald-800')}>
    <span className="min-w-0 flex-1">{children}</span>
    {retry && <button type="button" className="font-medium underline" onClick={retry}>Retry</button>}
    {dismiss && <button type="button" className="font-medium underline" onClick={dismiss}>Dismiss</button>}
  </div>
}

export function useFeedback() {
  const [notice, setNotice] = useState<{ text: string; error: boolean }>()
  useEffect(() => {
    if (!notice || notice.error) return
    const timer = window.setTimeout(() => setNotice(undefined), 3500)
    return () => window.clearTimeout(timer)
  }, [notice])
  const clear = () => setNotice(undefined)
  const message = notice && <Notice error={notice.error} dismiss={notice.error ? clear : undefined}>{notice.text}</Notice>
  return {
    clear,
    success: (text: string) => setNotice({ text, error: false }),
    failure: (error: unknown) => setNotice({ text: error instanceof Error ? error.message : String(error), error: true }),
    message,
    toast: message && <div className={'fixed bottom-5 left-1/2 z-40 w-max max-w-[90%] -translate-x-1/2 shadow-sm' +
      (notice?.error ? '' : ' pointer-events-none')}>{message}</div>,
  }
}
