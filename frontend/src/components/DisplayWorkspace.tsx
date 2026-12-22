import { localTimestamp } from '../api/time'
import { Notice } from './Feedback'
import { ArrowLeft, CalendarDays, ChevronRight, Cpu, Crop, Heart, Monitor, Send } from 'lucide-react'
import { api, type ContentItem, type Device, type NodeStatusResponse, type UpcomingRun } from '../api/client'
import { useNodeStatus } from '../api/useNodeStatus'
import { DeliveryStatus } from './DeliveryStatus'
import { Connection, DisplayedTitle, nextRunLabel, ViewPi } from './DisplayBar'
import { DisplayFrame } from './DisplayFrame'

interface WorkspaceProps {
  device: Device
  devices: Device[]
  item?: ContentItem
  version: number
  run?: UpcomingRun | null
  sending: boolean
  onSelectDevice: (id: number) => void
  onCancel: () => void
  onOpenCrop: (item: ContentItem) => void
  onSend: (item: ContentItem) => void
  onFavorite: (item: ContentItem) => void
  onViewPi: (id: number) => void
  onSchedule: () => void
}

export function DisplayWorkspace({
  device, devices, item, version, run, sending, onSelectDevice, onCancel, onOpenCrop, onSend, onFavorite, onViewPi, onSchedule,
}: WorkspaceProps) {
  return (
    <section aria-label="Display preview" className="frame-workspace mb-5 min-w-0 rounded-2xl border border-stone-200 bg-surface p-4 lg:p-6">
      <div className="mb-4 flex items-center justify-between gap-3">
        <select aria-label="Preview display" value={device.id} disabled={sending}
          className="max-w-[75%] truncate bg-transparent pr-1 text-xl font-semibold tracking-tight lg:text-2xl"
          onChange={event => onSelectDevice(Number(event.target.value))}>
          {devices.map(d => <option key={d.id} value={d.id}>{d.friendly_name}</option>)}
        </select>
        <Connection device={device} />
      </div>
      <div className={item ? '' : 'room-summary flex items-center gap-3 sm:block'}>
        <div className={item ? '' : 'w-24 shrink-0 sm:w-full'}>
          <DisplayFrame device={device} preview={item ? {
            url: api.previewUrl(item.id, device, version), title: item.title,
          } : undefined} />
        </div>
        <div className="my-3 flex min-w-0 flex-1 flex-wrap items-center justify-between gap-2 sm:my-4">
          <div className="min-w-0">
            <p className="text-xs text-stone-500">
              {item ? 'Preview' : device.managed ? 'Last confirmed image' : 'Last sent'} · {device.resolution} · {device.orientation}
            </p>
            <div className="mt-0.5 flex items-center text-base font-semibold" aria-live="polite">
              {item ? <span className="break-all">{item.title}</span> : <DisplayedTitle device={device} />}
              {item && <button type="button" className="gallery-action shrink-0" aria-pressed={item.favorite}
                aria-label={'Favorite ' + item.title} onClick={() => onFavorite(item)}>
                <Heart className={item.favorite ? 'size-4 fill-rose-500 text-rose-500' : 'size-4'} />
              </button>}
            </div>
          </div>
          {item ? (
            <button type="button" className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-tint px-3 py-2 text-sm font-semibold text-action"
              onClick={() => onOpenCrop(item)}><Crop className="size-4" /> Framing</button>
          ) : <ViewPi device={device} onOpen={onViewPi} />}
        </div>
      </div>
      {item ? (
        <div className="flex flex-wrap justify-end gap-2 text-sm font-medium">
          <button type="button" onClick={onCancel} className="rounded-lg border border-stone-200 px-3 py-2 hover:bg-stone-100">Cancel</button>
          <button type="button" disabled={sending} onClick={() => onSend(item)}
            className="inline-flex min-w-0 items-center gap-2 rounded-lg bg-action px-4 py-2.5 text-on-action hover:bg-action-hover disabled:opacity-50">
            <Send className="size-4 shrink-0" /><span className="break-all">{sending ? 'Sending…' : 'Send to ' + device.friendly_name}</span>
          </button>
        </div>
      ) : (
        <button type="button" onClick={onSchedule} className="flex w-full items-center gap-3 rounded-xl bg-stone-50 p-3 text-left hover:bg-tint">
          <span className="rounded-lg bg-tint p-2.5 text-action"><CalendarDays className="size-5" /></span>
          <span className="min-w-0 flex-1"><strong className="block text-sm font-semibold">{run === undefined ? 'Schedule' : nextRunLabel(run)}</strong>
            <span className="block truncate text-xs text-stone-500">{run?.name || 'View schedule'}</span>
          </span>
          <ChevronRight className="size-4" />
        </button>
      )}
      {device.delivery_status && (
        <div role="status" className="mt-3 flex items-center gap-1.5 text-xs text-stone-500">
          <DeliveryStatus status={device.delivery_status} /> {item && <DisplayedTitle device={device} />}
        </div>
      )}
    </section>
  )
}

function Reading({ name, value }: { name: string; value?: string | number | null }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-stone-200 py-2.5 text-sm">
      <dt className="text-stone-500">{name}</dt>
      <dd className="flex min-w-0 items-center gap-2 break-all font-medium tabular-nums">
        {typeof value === 'number' ? <><progress aria-label={name} className="h-1.5 w-20" max="100" value={value} />{Number(value.toFixed(1))}%</> : value || '—'}
      </dd>
    </div>
  )
}

export function PiStatus({ device, onBack }: { device: Device; onBack: () => void }) {
  const status = useNodeStatus(device)
  const error = status.data?.error
  const live = device.managed ? device : status.data?.device ?? device
  return (
    <section>
      <button type="button" className="mb-4 inline-flex items-center gap-1 text-sm font-semibold text-action" onClick={onBack}>
        <ArrowLeft className="size-4" /> Back to Library
      </button>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <h1 className="break-all text-2xl font-semibold">{live.friendly_name}</h1>
        <Connection device={live} />
        <DeliveryStatus status={live.delivery_status} />
      </div>
      {(status.isError || error) && <Notice error retry={() => status.refetch()}>{error || 'Could not load Pi status.'}</Notice>}
      <div className="grid gap-4 md:grid-cols-[1.4fr_1fr]">
        <figure className="grid min-w-0 grid-rows-[1fr_auto] rounded-xl border border-stone-200 bg-surface">
          <DisplayFrame device={live} />
          <figcaption className="flex flex-wrap justify-between gap-2 px-4 py-3 text-sm">
            <strong>{live.managed ? 'Last confirmed image' : 'Last sent'}</strong><DisplayedTitle device={live} />
          </figcaption>
        </figure>
        <div className="grid min-w-0 gap-4 sm:grid-cols-2 md:grid-cols-1">
          <PiDetails device={live} status={status.data} />
        </div>
      </div>
    </section>
  )
}

export function PiDetails({ device, status }: { device: Device; status?: NodeStatusResponse }) {
  const { info, metrics } = status ?? {}
  const revision = String(info?.revision || '')
  const software = revision && !device.node_version?.endsWith(' ' + revision)
    ? [device.node_version, revision.slice(0, 8)].filter(Boolean).join(' · ') : device.node_version
  const uptime = metrics?.uptime_seconds
  return <>
    <div className="min-w-0 rounded-xl border border-stone-200 bg-surface p-5">
      <h2 className="mb-2 flex items-center gap-2 font-semibold"><Monitor className="size-4 text-action" /> Display</h2>
      <dl>
        <Reading name="Model" value={device.display_name} />
        <Reading name="Resolution" value={device.resolution + ' · ' + device.orientation} />
        {info?.inky_version != null && <Reading name="Pimoroni Inky" value={String(info.inky_version)} />}
        <Reading name="Address" value={device.address} />
        {device.hostname && <Reading name="Hostname" value={device.hostname} />}
        <Reading name="Last contact" value={device.last_seen_at ? localTimestamp(device.last_seen_at) : undefined} />
      </dl>
      {device.managed && <a className="text-sm font-medium text-action hover:underline" href={'http://' + device.address + '/'}
        target="_blank" rel="noreferrer">Open local status page ↗</a>}
    </div>
    <div className="min-w-0 rounded-xl border border-stone-200 bg-surface p-5">
      <h2 className="mb-2 flex items-center gap-2 font-semibold"><Cpu className="size-4 text-action" /> Raspberry Pi</h2>
      <dl>
        <Reading name="Software" value={software} />
        {info?.os != null && <Reading name="OS" value={String(info.os)} />}
        {metrics?.cpu_percent != null && <Reading name="CPU" value={metrics.cpu_percent} />}
        {metrics?.memory_percent != null && <Reading name="Memory" value={metrics.memory_percent} />}
        {metrics?.disk_percent != null && <Reading name="Storage" value={metrics.disk_percent} />}
        {metrics?.temperature_c != null && <Reading name="CPU temperature" value={metrics.temperature_c + ' °C'} />}
        {uptime != null && <Reading name="Uptime" value={Math.floor(uptime / 3600) + ' h ' + Math.floor(uptime / 60) % 60 + ' min'} />}
      </dl>
      {!metrics?.supported && <p className="text-sm text-stone-500">{status ? 'No metrics reported.' : 'Loading Pi status…'}</p>}
    </div>
  </>
}
