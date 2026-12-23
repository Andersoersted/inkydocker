import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Send, X } from 'lucide-react'
import { api, type ContentItem, type Device, type PhotoComparison, type PhotoDraft, type SendHistoryRow } from '../api/client'
import { DeliveryStatus } from './DeliveryStatus'

interface Props {
  item: ContentItem
  device: Device
  crop: PhotoDraft
  onClose: () => void
  onSent: () => void
}

interface Preview {
  version: PhotoComparison
  url: string
  digest: string
}

export function PhotoComparisonDialog({ item, device, crop, onClose, onSent }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [previews, setPreviews] = useState<Preview[]>([])
  const [sending, setSending] = useState<PhotoComparison['method']>()
  const [sent, setSent] = useState<SendHistoryRow>()
  const [error, setError] = useState<string>()
  const history = useQuery({
    queryKey: ['node-history', device.id],
    queryFn: () => api.deviceHistory(device.id),
    enabled: !!sent,
  })
  // Follow this specific attempt, even if a schedule sends something else later.
  const delivery = sent && (history.data?.history.find(row => row.id === sent.id) ?? sent)
  const waiting = device.frame_pending || delivery?.status === 'queued' || delivery?.status === 'refreshing'
  const profile = crop.photo_profile[0].toUpperCase() + crop.photo_profile.slice(1)
  const portrait = device.orientation === 'portrait'

  useEffect(() => {
    const element = dialog.current!
    element.showModal()
    return () => element.close()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const frames: Preview[] = []
    const versions: PhotoComparison[] = [
      { device_id: device.id, method: 'pimoroni' },
      { device_id: device.id, method: 'hub', crop },
    ]
    async function prepare() {
      // Decode large originals one at a time.
      for (const version of versions) {
        const { blob, digest } = await api.previewComparison(item.id, version, controller.signal)
        if (controller.signal.aborted) return
        frames.push({ version, digest, url: URL.createObjectURL(blob) })
      }
      setPreviews(frames)
    }
    prepare().catch(err => {
      if (!controller.signal.aborted) setError(err.message)
    })
    return () => {
      controller.abort()
      frames.forEach(frame => URL.revokeObjectURL(frame.url))
    }
  }, [crop, device.id, item.id])

  async function send(frame: Preview) {
    setSending(frame.version.method)
    setError(undefined)
    try {
      const result = await api.sendComparison(item.id, frame.version, frame.digest)
      setSent(result.history)
      onSent()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setSending(undefined)
    }
  }

  return (
    <dialog ref={dialog} aria-labelledby="comparison-title"
      onCancel={event => { event.preventDefault(); if (!sending) onClose() }}
      className="fixed inset-0 m-auto max-h-[92dvh] w-[min(94vw,1040px)] overflow-auto rounded-2xl bg-surface p-5 text-stone-900 shadow-xl backdrop:bg-stone-950/75 sm:p-7">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 id="comparison-title" className="text-xl font-semibold">Compare on {device.friendly_name}</h2>
          <p className="mt-1 text-sm text-stone-600">Send one version at a time. Both are one-time tests and leave your saved edits and schedules unchanged.</p>
        </div>
        <button type="button" aria-label="Close comparison" disabled={!!sending} onClick={onClose}
          className="rounded-lg p-2 text-stone-500 hover:bg-stone-100"><X className="size-5" /></button>
      </div>
      {error && <p role="alert" className="mt-4 text-sm text-red-700">{error}</p>}
      {!previews.length && !error && <p role="status" className="py-12 text-center text-sm">Preparing both previews…</p>}
      <div className="mt-5 grid gap-6 sm:grid-cols-2">
        {previews.map(frame => {
          const original = frame.version.method === 'pimoroni'
          const name = original ? 'Pimoroni Original' : 'Hub · ' + profile
          return (
            <section key={name} className="flex min-w-0 flex-col gap-3">
              <h3 className="font-semibold">{name}</h3>
              <div className="overflow-hidden rounded-xl bg-stone-950">
                <img src={frame.url} alt={name + ' ink preview'}
                  className={portrait ? 'mx-auto max-h-[42dvh] max-w-full object-contain' : 'aspect-[5/3] w-full'} />
              </div>
              <p className="flex-1 text-sm leading-5 text-stone-600">
                {original ? 'Resizes the entire photo using Pimoroni’s default settings. Photos with different proportions will stretch.'
                  : (crop.fit_mode === 'cover' ? 'Uses your current crop' : 'Fits the whole photo with your chosen background') +
                    ' and the ' + profile + ' profile.'}
              </p>
              <button type="button" disabled={!!sending || waiting || !device.online || !!device.maintenance}
                onClick={() => send(frame)}
                className="flex min-h-11 items-center justify-center gap-2 rounded-full bg-action px-3 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50">
                <Send className="size-4" /> {sending === frame.version.method ? 'Sending…' :
                  original ? 'Send Pimoroni Original' : 'Send hub version'}
              </button>
            </section>
          )
        })}
      </div>
      <div role="status" className="mt-5 flex flex-wrap items-center gap-2 border-t border-stone-200 pt-4 text-sm text-stone-600">
        {delivery && <>{delivery.message}<DeliveryStatus status={delivery.status} /></>}
        {!device.online ? 'The display is offline.' : device.maintenance ? 'Display maintenance in progress.'
          : waiting ? 'Wait for the display to finish refreshing.' : 'Actual ink colours depend on the light.'}
      </div>
    </dialog>
  )
}
