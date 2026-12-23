import { localTimestamp } from '../api/time'
import { Notice } from './Feedback'
import { ArrowLeft, Cpu, Monitor } from 'lucide-react'
import type { Device, NodeStatusResponse } from '../api/client'
import { useNodeStatus } from '../api/useNodeStatus'
import { DeliveryStatus } from './DeliveryStatus'
import { Connection, DisplayedTitle } from './DisplayWall'
import { DisplayFrame } from './DisplayFrame'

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
        <h1 className="text-4xl leading-tight font-bold break-all">{live.friendly_name}</h1>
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
    <div className="min-w-0 rounded-[1.25rem] bg-surface p-5">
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
    <div className="min-w-0 rounded-[1.25rem] bg-surface p-5">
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
