import { ArrowUpRight, Crop, Plus, Send } from 'lucide-react'
import { api, type ContentItem, type Device, type UpcomingRun } from '../api/client'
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
    <span className="inline-flex items-center gap-1.5 text-sm font-semibold">
      <span className={'size-2 rounded-full ' + (device.online ? 'bg-[light-dark(#075a38,#7fe0ae)]' : 'border-2 border-current')} />
      {device.online ? 'Online' : 'Offline'}
    </span>
  )
}

export function DisplayedTitle({ device }: { device: Device }) {
  const prior = device.last_sent && (device.frame_pending || device.delivery_status === 'error')
  return <span className="truncate">
    {prior ? 'Previous · ' : ''}{device.last_sent?.title ?? (device.last_sent_at ? 'Last image' : device.delivery_status ? '' : 'Nothing sent yet')}
  </span>
}

/** Colour of the wall behind a display. Neighbours in the list never share one. */
export function wallColor(devices: Device[], id?: number) {
  const index = Math.max(0, devices.findIndex(d => d.id === id))
  return { '--wall': `var(--wall-${index % 4 + 1})` } as React.CSSProperties
}

interface DisplayWallProps {
  devices: Device[]
  selectedDeviceId: number | null
  runs?: UpcomingRun[]
  /** Smaller frames, leaving more room for an open album. */
  compact: boolean
  loaded: boolean
  preview?: { item: ContentItem; version: number }
  sending: boolean
  onSelectDevice: (id: number) => void
  onViewPi: (id: number) => void
  onGoToDisplays: () => void
  onSchedule: (id: number, item?: ContentItem) => void
  onSend: (item: ContentItem) => void
  onOpenCrop: (item: ContentItem) => void
  onCancel: () => void
}

/** The displays as they hang at home. A chosen photo is tried in the selected frame first. */
export function DisplayWall({
  devices, selectedDeviceId, runs, compact, loaded, preview, sending,
  onSelectDevice, onViewPi, onGoToDisplays, onSchedule, onSend, onOpenCrop, onCancel,
}: DisplayWallProps) {
  if (!devices.length) {
    return <div className="walls"><div className="wall flex-wrap justify-between">
      {loaded && <>
        <p className="max-w-lg text-lg font-semibold">No e-ink displays connected yet. Add your first display to start sending images.</p>
        <button type="button" onClick={onGoToDisplays} className="wall-button primary"><Plus className="size-4.5" /> Add Display</button>
      </>}
    </div></div>
  }
  const byDevice = new Map(runs?.map(run => [run.device_id, run]))
  return (
    <div className={compact ? 'walls compact-walls' : 'walls'}>
      {devices.map(device => {
        const active = device.id === selectedDeviceId
        const shown = active ? preview : undefined
        const item = shown?.item
        return (
          <section key={device.id} className="wall" data-active={active} data-preview={!!item} style={wallColor(devices, device.id)}
            aria-label={active ? 'Display preview' : device.friendly_name}>
            <DisplayFrame device={device} preview={item && {
              url: api.previewUrl(item.id, device, shown!.version), title: item.title,
            }} />
            <div className="wall-text">
              <Connection device={device} />
              <h2 className={'mt-0.5 mb-1.5 leading-none font-bold wrap-anywhere ' + (active ? 'text-3xl lg:text-[2.5rem]' : 'text-xl lg:text-3xl')}
                title={device.resolution + ' · ' + device.orientation}>{device.friendly_name}</h2>
              <div aria-live="polite" className="flex flex-wrap items-center gap-x-2 gap-y-1 font-semibold">
                {item ? <span className="wrap-anywhere">Preview · {item.title}</span> : <DisplayedTitle device={device} />}
                <DeliveryStatus status={device.delivery_status} />
              </div>
              {runs && <p className="text-sm wrap-anywhere">{nextRunLabel(byDevice.get(device.id) ?? null)}</p>}
              {active && <div className="mt-3 flex flex-wrap gap-2">
                {item ? <>
                  <button type="button" className="wall-button primary" disabled={sending} aria-label={'Send to ' + device.friendly_name}
                    onClick={() => onSend(item)}><Send className="size-4.5" /> {sending ? 'Sending…' : 'Send'}</button>
                  <button type="button" className="wall-button" onClick={() => onSchedule(device.id, item)}>Schedule</button>
                  <button type="button" className="wall-button" onClick={() => onOpenCrop(item)}><Crop className="size-4.5" /> Framing</button>
                  <button type="button" className="wall-button" onClick={onCancel}>Cancel</button>
                </> : <>
                  <button type="button" className="wall-button" aria-label={'Schedule for ' + device.friendly_name}
                    onClick={() => onSchedule(device.id)}>Schedule</button>
                  <button type="button" className="wall-button" aria-label={'View Pi for ' + device.friendly_name}
                    onClick={() => onViewPi(device.id)}>View Pi <ArrowUpRight className="size-4.5" /></button>
                </>}
              </div>}
              {!active && <button type="button" className="wall-button mt-3 max-lg:hidden" aria-label={'Choose ' + device.friendly_name}
                onClick={() => onSelectDevice(device.id)}>Choose</button>}
            </div>
            {!active && <button type="button" className="wall-button shrink-0 lg:hidden" aria-label={'Choose ' + device.friendly_name}
              onClick={() => onSelectDevice(device.id)}>Choose</button>}
          </section>
        )
      })}
    </div>
  )
}
