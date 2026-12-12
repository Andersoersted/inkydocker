import { api, type Device } from '../api/client'

const labels: Record<string, string> = {
  queued: 'Queued', refreshing: 'Refreshing', success: 'Displayed',
  unchanged: 'Unchanged', error: 'Failed', superseded: 'Superseded',
}

export function DeliveryStatus({ status }: { status: string | null }) {
  if (!status) return null
  const color = status === 'error' ? 'bg-red-50 text-red-700'
    : status === 'success' ? 'bg-emerald-50 text-emerald-700'
    : status === 'refreshing' || status === 'queued' ? 'bg-amber-50 text-amber-800'
    : 'bg-stone-100 text-stone-600'
  return <span className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium ${color}`}>
    {labels[status] ?? status}
  </span>
}

// An album replacement or a crop edit can change the library thumbnail even
// while the device is offline. For managed devices only show confirmed pixels.
export function confirmedPreview(device: Device) {
  if (!device.managed) return device.last_sent?.thumbnail_url
  if (device.last_sent_at) return api.getNodePreviewUrl(device.id, Date.parse(device.last_sent_at))
}
