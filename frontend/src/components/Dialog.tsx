import { useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'

export function Dialog({ children, titleId, onClose, busy, className }: {
  children: ReactNode
  titleId: string
  onClose: () => void
  busy?: boolean
  className: string
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const element = ref.current!
    element.showModal()
    return () => element.close()
  }, [])
  return <dialog ref={ref} aria-labelledby={titleId}
    onCancel={event => { event.preventDefault(); if (!busy) onClose() }}
    className={'fixed inset-0 m-auto max-h-[94dvh] max-w-[94vw] rounded-2xl bg-surface text-stone-900 shadow-xl backdrop:bg-stone-950/50 ' + className}>
    {children}
  </dialog>
}

interface Confirmation {
  question: string
  detail?: string
  action: string
  cancelLabel?: string
  destructive?: boolean
  proceed: () => void
}

// Keep confirmations scoped to their page and discard pending actions on navigation.
export function useConfirmation() {
  const [request, ask] = useState<Confirmation>()
  const id = useId()
  const cancel = () => ask(undefined)
  const dialog = request && (
    <Dialog titleId={id} onClose={cancel} className="w-96 p-5 sm:p-6">
      <h2 id={id} className="wrap-anywhere text-lg font-semibold">{request.question}</h2>
      {request.detail && <p className="mt-2 text-sm text-stone-600">{request.detail}</p>}
      <div className="mt-5 flex flex-wrap justify-end gap-2">
        <button type="button" className="control" onClick={cancel}>{request.cancelLabel ?? 'Cancel'}</button>
        <button type="button" className={'control ' + (request.destructive ? 'danger' : 'primary')}
          onClick={() => { cancel(); request.proceed() }}>{request.action}</button>
      </div>
    </Dialog>
  )
  return { ask, dialog }
}
