import { Monitor, Wifi, WifiOff } from 'lucide-react'
import type { Device } from '../api/client'
import { confirmedPreview, DeliveryStatus } from './DeliveryStatus'

interface DisplayBarProps {
  devices: Device[]
  selectedDeviceId: number | null
  onSelectDevice: (id: number) => void
  onGoToDisplays: () => void
}

export function DisplayBar({
  devices,
  selectedDeviceId,
  onSelectDevice,
  onGoToDisplays,
}: DisplayBarProps) {
  if (devices.length === 0) {
    return (
      <div className="mb-6 flex items-center justify-between rounded-2xl border border-dashed border-stone-300 bg-white px-5 py-4">
        <div className="flex items-center gap-3 text-stone-600">
          <Monitor className="h-5 w-5 text-stone-400" />
          <span className="text-sm">No e-ink displays connected yet. Add your first display to start sending images.</span>
        </div>
        <button
          onClick={onGoToDisplays}
          className="rounded-xl bg-stone-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-stone-800"
        >
          Add Display
        </button>
      </div>
    )
  }

  return (
    <div className="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {devices.map((device) => {
        const active = device.id === selectedDeviceId
        return (
          <button
            key={device.id}
            type="button"
            onClick={() => onSelectDevice(device.id)}
            className={`group flex items-center gap-3.5 rounded-2xl border p-3 text-left transition ${
              active
                ? 'border-stone-900 bg-white shadow-sm ring-2 ring-stone-900/10'
                : 'border-stone-200 bg-white/80 hover:border-stone-300 hover:bg-white'
            }`}
          >
            <div className="relative h-14 w-20 shrink-0 overflow-hidden rounded-xl border border-stone-200 bg-stone-100">
              {confirmedPreview(device) ? (
                <img
                  src={confirmedPreview(device)}
                  alt={device.last_sent?.title ?? 'Confirmed preview'}
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex h-full w-full items-center justify-center text-stone-400">
                  <Monitor className="h-5 w-5" />
                </div>
              )}
              <span
                className="absolute bottom-1 left-1 h-2.5 w-2.5 rounded-full ring-2 ring-white"
                style={{ backgroundColor: device.color }}
              />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <span className="truncate text-sm font-semibold text-stone-900">
                  {device.friendly_name}
                </span>
                {device.online ? (
                  <Wifi className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5 shrink-0 text-stone-400" />
                )}
              </div>
              <p className="mt-0.5 text-xs text-stone-500">
                {device.resolution} · {device.orientation}
              </p>
              <div aria-live="polite" className="mt-1 flex items-center gap-1 text-xs text-stone-500">
                <DeliveryStatus status={device.delivery_status} />
                <span className="truncate">{device.last_sent && (device.frame_pending || device.delivery_status === 'error') ? 'Previous · ' : ''}{device.last_sent?.title ?? (
                  device.last_sent_at ? 'Last image' : device.delivery_status ? '' : 'Nothing sent yet'
                )}</span>
              </div>
            </div>
          </button>
        )
      })}
    </div>
  )
}
