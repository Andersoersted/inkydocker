import { ArrowUpRight, CalendarDays, ChevronRight, Monitor } from 'lucide-react'
import type { Device, UpcomingRun } from '../api/client'
import { hubDate, zoneHint } from '../api/time'
import { DeliveryStatus } from './DeliveryStatus'
import { DisplayFrame } from './DisplayFrame'

export function nextRunLabel(run: UpcomingRun | null) {
  if (!run) return 'No upcoming runs'
  const time = new Date(run.next_run_at)
  const timeZone = run.timezone
  const today = hubDate(time, timeZone) === hubDate(new Date(), timeZone)
  const at = time.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', timeZone })
  const zone = zoneHint(timeZone)
  const day = today ? 'at' : time.toLocaleDateString(undefined, { month: 'short', day: 'numeric', timeZone }) + ' ·'
  return 'Next ' + day + ' ' + at + (zone ? ' ' + zone : '')
}

export function Connection({ device }: { device: Device }) {
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium ${device.online ? 'text-emerald-700' : 'text-stone-500'}`}>
      <span className={`size-1.5 rounded-full ${device.online ? 'bg-emerald-500' : 'bg-stone-400'}`} />
      {device.online ? 'Online' : 'Offline'}
    </span>
  )
}

export function ViewPi({ device, onOpen }: { device: Device; onOpen: (id: number) => void }) {
  return (
    <button type="button" className="relative inline-flex min-h-11 shrink-0 items-center gap-0.5 text-xs font-semibold text-action hover:underline sm:text-sm"
      aria-label={'View Pi for ' + device.friendly_name} onClick={() => onOpen(device.id)}>
      View Pi <ArrowUpRight className="size-4" />
    </button>
  )
}

export function DisplayedTitle({ device }: { device: Device }) {
  const prior = device.last_sent && (device.frame_pending || device.delivery_status === 'error')
  return <span className="truncate">
    {prior ? 'Previous · ' : ''}{device.last_sent?.title ?? (device.last_sent_at ? 'Last image' : device.delivery_status ? '' : 'Nothing sent yet')}
  </span>
}

interface DisplayBarProps {
  devices: Device[]
  selectedDeviceId: number | null
  runs?: UpcomingRun[]
  onSelectDevice: (id: number) => void
  onViewPi: (id: number) => void
  onGoToDisplays: () => void
}

export function DisplayBar({ devices, selectedDeviceId, runs, onSelectDevice, onViewPi, onGoToDisplays }: DisplayBarProps) {
  if (!devices.length) {
    return (
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-dashed border-stone-300 bg-surface p-5">
        <div className="flex items-center gap-3 text-sm text-stone-600">
          <Monitor className="size-5 shrink-0 text-action" />
          No e-ink displays connected yet. Add your first display to start sending images.
        </div>
        <button type="button" onClick={onGoToDisplays}
          className="rounded-lg bg-action px-4 py-2 text-sm font-medium text-on-action hover:bg-action-hover">
          Add Display
        </button>
      </div>
    )
  }
  const byDevice = new Map(runs?.map(run => [run.device_id, run]))
  return (
    <div className="mb-6 grid gap-3 md:grid-cols-2 md:gap-4 lg:mb-8">
      {devices.map(device => {
        const active = device.id === selectedDeviceId
        const run = byDevice.get(device.id)
        return (
          <div key={device.id}
            className={`relative flex items-center gap-2 rounded-xl border bg-surface p-3 transition hover:border-action lg:gap-4 lg:p-4 ${active && devices.length > 1 ? 'border-action/60' : 'border-stone-200'}`}>
            <div className="w-[20%] max-w-28 shrink-0 sm:w-[24%]">
              <DisplayFrame device={device} compact />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <button type="button" aria-pressed={active} onClick={() => onSelectDevice(device.id)}
                  title={device.friendly_name + ' · ' + device.resolution + ' · ' + device.orientation}
                  className="inline-flex min-w-0 items-center gap-1 text-left text-sm font-semibold tracking-tight after:absolute after:inset-0 after:rounded-xl hover:text-action lg:text-base">
                  <span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: device.color }} />
                  <span className="truncate">{device.friendly_name}</span>
                  <ChevronRight className="size-3.5 shrink-0 text-stone-500" />
                </button>
                <Connection device={device} />
              </div>
              <p className="mt-1 flex items-center gap-1.5 wrap-anywhere text-xs text-stone-600 sm:text-[13px]">
                <CalendarDays className="size-3.5 shrink-0 text-action" />
                {runs ? nextRunLabel(run ?? null) : device.resolution + ' · ' + device.orientation}
              </p>
              <div aria-live="polite" className="mt-1 flex items-center gap-1.5 text-xs text-stone-500">
                <DeliveryStatus status={device.delivery_status} />
                <DisplayedTitle device={device} />
              </div>
            </div>
            <ViewPi device={device} onOpen={onViewPi} />
          </div>
        )
      })}
    </div>
  )
}
