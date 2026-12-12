import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  ArrowLeft,
  CalendarClock,
  Cpu,
  Download,
  Eraser,
  HardDrive,
  History,
  Image as ImageIcon,
  Monitor,
  Power,
  RefreshCw,
  RotateCw,
  Settings,
  Sparkles,
  Terminal,
  Thermometer,
  Trash2,
  Upload,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { api, type Device, type NodeAction } from '../api/client'
import { DeliveryStatus } from './DeliveryStatus'

interface NodeControlPanelProps {
  device: Device
  onBack: () => void
  onChanged: () => void
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6']

type PanelTab = 'overview' | 'settings' | 'logs' | 'history'

function formatUptime(seconds?: number | null): string {
  if (!seconds || seconds < 0) return '—'
  const d = Math.floor(seconds / 86400)
  const h = Math.floor((seconds % 86400) / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  if (d > 0) return `${d}d ${h}h ${m}m`
  if (h > 0) return `${h}h ${m}m`
  return `${m}m`
}

function MetricBar({
  label,
  value,
  icon: Icon,
  unit = '%',
}: {
  label: string
  value?: number | null
  icon: typeof Cpu
  unit?: string
}) {
  const pct = typeof value === 'number' ? Math.max(0, Math.min(100, value)) : null
  const barColor =
    pct === null
      ? 'bg-stone-200'
      : pct > 85
        ? 'bg-red-500'
        : pct > 65
          ? 'bg-amber-500'
          : 'bg-emerald-500'

  return (
    <div className="rounded-xl border border-stone-200 bg-stone-50/70 p-3">
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span className="flex items-center gap-1.5 font-medium text-stone-600">
          <Icon className="h-3.5 w-3.5 text-stone-400" />
          {label}
        </span>
        <span className="font-semibold text-stone-900">
          {typeof value === 'number' ? `${value.toFixed(1)}${unit}` : '—'}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-stone-200">
        <div className={`h-full rounded-full transition-all ${barColor}`} style={{ width: `${pct ?? 0}%` }} />
      </div>
    </div>
  )
}

export function NodeControlPanel({ device, onBack, onChanged }: NodeControlPanelProps) {
  const [tab, setTab] = useState<PanelTab>('overview')
  const [previewTs, setPreviewTs] = useState(() => Date.now())
  const [previewFailed, setPreviewFailed] = useState(false)
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [notice, setNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)

  // Editable settings state
  const [friendlyName, setFriendlyName] = useState(device.friendly_name)
  const [address, setAddress] = useState(device.address)
  const [resolution, setResolution] = useState(device.resolution)
  const [orientation, setOrientation] = useState<'landscape' | 'portrait'>(device.orientation)
  const [color, setColor] = useState(device.color)
  const [apiToken, setApiToken] = useState('')
  const [savingSettings, setSavingSettings] = useState(false)

  // Scheduled maintenance state
  const [autoUpdateEnabled, setAutoUpdateEnabled] = useState(device.auto_update_enabled)
  const [autoUpdateKind, setAutoUpdateKind] = useState<'app' | 'os' | 'both'>(
    device.auto_update_kind || 'both',
  )
  const [autoUpdateDay, setAutoUpdateDay] = useState<Device['auto_update_day']>(
    device.auto_update_day || 'sun',
  )
  const [autoUpdateTime, setAutoUpdateTime] = useState(device.auto_update_time || '03:00')
  const [savingUpdateSchedule, setSavingUpdateSchedule] = useState(false)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    setFriendlyName(device.friendly_name)
    setAddress(device.address)
    setResolution(device.resolution)
    setOrientation(device.orientation)
    setColor(device.color)
    setAutoUpdateEnabled(device.auto_update_enabled)
    setAutoUpdateKind(device.auto_update_kind || 'both')
    setAutoUpdateDay(device.auto_update_day || 'sun')
    setAutoUpdateTime(device.auto_update_time || '03:00')
  }, [
    device.id,
    device.friendly_name,
    device.address,
    device.resolution,
    device.orientation,
    device.color,
    device.auto_update_enabled,
    device.auto_update_kind,
    device.auto_update_day,
    device.auto_update_time,
  ])

  const statusQuery = useQuery({
    // Probing a standalone display updates last_seen_at. Keep this query
    // independent of managed device events to avoid triggering another probe.
    queryKey: [device.managed ? 'node-status' : 'standalone-status', device.id],
    queryFn: () => api.getNodeStatus(device.id),
    refetchInterval: device.managed ? false : 10_000,
  })

  const logsQuery = useQuery({
    queryKey: ['node-logs', device.id],
    queryFn: () => api.getNodeLogs(device.id, 120),
    enabled: tab === 'logs',
  })

  const historyQuery = useQuery({
    queryKey: ['node-history', device.id],
    queryFn: () => api.deviceHistory(device.id),
    enabled: tab === 'history',
  })

  const liveDevice = device.managed ? device : (statusQuery.data?.device ?? device)
  const isOnline = liveDevice.online
  const metrics = statusQuery.data?.metrics
  const info = statusQuery.data?.info
  const maintenanceDisabled = device.managed && info?.https !== true
  const current = !!info?.revision && info.revision === info.available_revision
  useEffect(() => {
    if (notice?.type !== 'ok') return
    const timer = setTimeout(() => setNotice(null), 3000)
    return () => clearTimeout(timer)
  }, [notice])
  useEffect(() => {
    if (liveDevice.managed && liveDevice.last_sent_at) {
      setPreviewFailed(false)
      setPreviewTs(Date.now())
    }
  }, [liveDevice.managed, liveDevice.last_sent_at])

  function flash(type: 'ok' | 'err', text: string) {
    setNotice({ type, text })
  }

  async function handleAction(action: NodeAction, confirmText?: string) {
    if (confirmText && !confirm(confirmText)) return
    setBusyAction(action)
    setNotice(null)
    try {
      const res = await api.runNodeAction(device.id, action)
      const msg =
        (typeof res.result?.message === 'string' && res.result.message) ||
        `Action '${action}' completed.`
      flash('ok', msg)
      if (!device.managed && (action === 'clear' || action === 'test')) {
        setPreviewFailed(false)
        setPreviewTs(Date.now())
      }
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      flash('err', (err as Error).message)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleFlipOrientation() {
    const next = liveDevice.orientation === 'landscape' ? 'portrait' : 'landscape'
    setBusyAction('orientation')
    setNotice(null)
    try {
      await api.updateDevice(device.id, { orientation: next, sync_remote: true })
      flash('ok', `Orientation switched to ${next}.`)
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      flash('err', (err as Error).message)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleDirectUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setBusyAction('upload')
    setNotice(null)
    try {
      await api.uploadDirectToNode(device.id, file)
      flash('ok', device.managed ? 'Photo accepted for delivery.' : `Sent "${file.name}" to ${liveDevice.friendly_name}.`)
      if (!device.managed) {
        setPreviewFailed(false)
        setPreviewTs(Date.now())
      }
      if (tab === 'history') historyQuery.refetch()
      onChanged()
    } catch (err) {
      flash('err', (err as Error).message)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleSaveSettings(e: React.FormEvent) {
    e.preventDefault()
    setSavingSettings(true)
    setNotice(null)
    try {
      const payload: Record<string, unknown> = {
        friendly_name: friendlyName,
        address,
        resolution,
        orientation,
        color,
        sync_remote: true,
      }
      if (apiToken.trim()) {
        payload.api_token = apiToken.trim()
      }
      await api.updateDevice(device.id, payload)
      setApiToken('')
      flash('ok', 'Node settings saved.')
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      flash('err', (err as Error).message)
    } finally {
      setSavingSettings(false)
    }
  }

  async function handleSaveUpdateSchedule(e: React.FormEvent) {
    e.preventDefault()
    setSavingUpdateSchedule(true)
    setNotice(null)
    try {
      await api.updateDevice(device.id, {
        auto_update_enabled: autoUpdateEnabled,
        auto_update_kind: autoUpdateKind,
        auto_update_day: autoUpdateDay,
        auto_update_time: autoUpdateTime,
      })
      flash(
        'ok',
        autoUpdateEnabled
          ? `Scheduled updates saved (${autoUpdateDay} at ${autoUpdateTime}).`
          : 'Scheduled updates disabled.',
      )
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      flash('err', (err as Error).message)
    } finally {
      setSavingUpdateSchedule(false)
    }
  }

  async function handleDelete() {
    if (!confirm(`Remove "${liveDevice.friendly_name}" from InkyDocker?`)) return
    await api.deleteDevice(device.id)
    onChanged()
    onBack()
  }

  return (
    <div className="space-y-6">
      {/* Top Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-stone-200 bg-white p-5">
        <div className="flex items-center gap-3.5">
          <button
            type="button"
            onClick={onBack}
            className="flex h-9 w-9 items-center justify-center rounded-xl border border-stone-200 text-stone-600 hover:bg-stone-100"
            title="Back to Displays"
          >
            <ArrowLeft className="h-4 w-4" />
          </button>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className="h-3 w-3 rounded-full"
                style={{ backgroundColor: liveDevice.color }}
              />
              <h1 className="text-lg font-semibold text-stone-900">{liveDevice.friendly_name}</h1>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                  isOnline ? 'bg-emerald-50 text-emerald-700' : 'bg-stone-100 text-stone-500'
                }`}
              >
                {isOnline ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
                {isOnline ? 'Connected' : 'Offline'}
              </span>
              {liveDevice.node_version && (
                <span className="rounded-full bg-stone-100 px-2 py-0.5 text-[11px] font-medium text-stone-600">
                  {liveDevice.node_version}
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-stone-500">
              {liveDevice.address}
              {liveDevice.hostname ? ` · ${liveDevice.hostname}` : ''} · {liveDevice.display_name} ·{' '}
              {liveDevice.resolution} · {liveDevice.orientation}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setPreviewFailed(false)
              setPreviewTs(Date.now())
              statusQuery.refetch()
            }}
            disabled={statusQuery.isFetching}
            className="flex items-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${statusQuery.isFetching ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {liveDevice.managed && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-stone-200 bg-white px-4 py-3 text-xs text-stone-600">
          <div className="flex flex-wrap items-center gap-2" role="status">
            <DeliveryStatus status={liveDevice.delivery_status} />
            {liveDevice.maintenance ? <span>{liveDevice.maintenance === 'reboot' ? 'Restart' : 'Update'} {liveDevice.maintenance_status}</span>
              : liveDevice.delivery_status === 'error' ? 'Refresh failed. See Recent Sends for details.'
              : liveDevice.delivery_status === 'unchanged' ? 'The same image was already on the screen.'
              : liveDevice.frame_pending ? 'Waiting for display confirmation…'
              : liveDevice.last_sent_at ? 'Preview confirmed by the display.' : 'Ready for the first image.'}
          </div>
          <a className="font-medium underline" href={`http://${liveDevice.address}/`} target="_blank" rel="noreferrer">Open local status page ↗</a>
        </div>
      )}
      {notice && (
        <div
          className={`rounded-xl border px-4 py-3 text-sm ${
            notice.type === 'ok'
              ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
              : 'border-red-200 bg-red-50 text-red-700'
          }`}
        >
          {notice.text}
        </div>
      )}

      {statusQuery.data?.error && !isOnline && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
          Could not reach node at <strong>{liveDevice.address}</strong>: {statusQuery.data.error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Live Screen Preview + Quick Display Controls */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-stone-200 bg-white p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-stone-900">
                <Monitor className="h-4 w-4 text-stone-500" />
                Live Screen Preview
              </h2>
              <button
                type="button"
                onClick={() => {
                  setPreviewFailed(false)
                  setPreviewTs(Date.now())
                }}
                className="text-xs font-medium text-stone-500 hover:text-stone-900"
              >
                Reload
              </button>
            </div>

            <div className="relative overflow-hidden rounded-xl border border-stone-200 bg-stone-100 aspect-[5/3] flex items-center justify-center">
              {!previewFailed && (!liveDevice.managed || liveDevice.last_sent_at) ? (
                <img
                  src={api.getNodePreviewUrl(device.id, previewTs)}
                  alt="Current e-ink screen"
                  onError={() => setPreviewFailed(true)}
                  className="h-full w-full object-contain"
                />
              ) : !liveDevice.managed && liveDevice.last_sent ? (
                <img
                  src={liveDevice.last_sent.thumbnail_url}
                  alt={liveDevice.last_sent.title}
                  className="h-full w-full object-contain opacity-90"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-stone-400">
                  <ImageIcon className="h-8 w-8" />
                  <span className="text-xs">{device.managed && !liveDevice.last_sent_at ? 'Send a photo to see the first preview' : 'No live screen preview available'}</span>
                </div>
              )}
            </div>

            {/* Quick Display Controls */}
            <div className="mt-4 grid grid-cols-2 gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleDirectUpload}
                className="hidden"
              />
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => fileInputRef.current?.click()}
                className="col-span-2 flex items-center justify-center gap-2 rounded-xl bg-stone-900 px-4 py-2.5 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
              >
                <Upload className="h-3.5 w-3.5" />
                {busyAction === 'upload' ? 'Sending to display…' : 'Send Image Directly to Node'}
              </button>

              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleFlipOrientation}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
              >
                <RotateCw className="h-3.5 w-3.5" />
                Flip to {liveDevice.orientation === 'landscape' ? 'Portrait' : 'Landscape'}
              </button>

              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => handleAction('test')}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {busyAction === 'test' ? 'Showing…' : 'Show Info Card'}
              </button>

              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() =>
                  handleAction('clear', 'Clear the e-ink display to blank white?')
                }
                className="col-span-2 flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
              >
                <Eraser className="h-3.5 w-3.5" />
                {busyAction === 'clear' ? 'Clearing…' : 'Clear Screen'}
              </button>
            </div>
          </div>
        </div>

        {/* Right: Telemetry + Tabs */}
        <div className="space-y-4 lg:col-span-7">
          {/* Sub-tabs */}
          <div className="flex flex-wrap gap-1 rounded-2xl border border-stone-200 bg-white p-1.5">
            {(
              [
                ['overview', 'Telemetry & System', Activity],
                ['settings', 'Node Settings', Settings],
                ['logs', 'Live Logs', Terminal],
                ['history', 'Send History', History],
              ] as const
            ).filter(([key]) => !device.managed || key !== 'logs').map(([key, label, Icon]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`flex flex-1 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium transition ${
                  tab === key
                    ? 'bg-stone-900 text-white'
                    : 'text-stone-600 hover:bg-stone-100 hover:text-stone-900'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </div>

          {tab === 'overview' && (
            <div className="space-y-4">
              {/* Telemetry Card */}
              <div className="rounded-2xl border border-stone-200 bg-white p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-stone-900">System Telemetry</h3>
                  {metrics?.supported && (
                    <span className="text-xs text-stone-500">
                      Uptime: {formatUptime(metrics.uptime_seconds)}
                      {metrics.ip_address ? ` · ${metrics.ip_address}` : ''}
                    </span>
                  )}
                </div>

                {metrics?.supported ? (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <MetricBar label="CPU Usage" value={metrics.cpu_percent} icon={Cpu} />
                    <MetricBar label="Memory" value={metrics.memory_percent} icon={Activity} />
                    <MetricBar label="Disk Usage" value={metrics.disk_percent} icon={HardDrive} />
                    <MetricBar
                      label="CPU Temp"
                      value={metrics.temperature_c}
                      icon={Thermometer}
                      unit="°C"
                    />
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50 px-4 py-6 text-center text-xs text-stone-500">
                    {device.managed ? 'Waiting for the display to report its metrics.' : isOnline
                      ? 'This node does not expose /api/v1/metrics. Update inky-node for live telemetry.'
                      : 'Connect the node to view live CPU, memory, disk, and temperature metrics.'}
                  </div>
                )}
              </div>

              {/* System Administration Card */}
              <div className="rounded-2xl border border-stone-200 bg-white p-5">
                <h3 className="mb-1 text-sm font-semibold text-stone-900">System Administration</h3>
                <p className="mb-4 text-xs text-stone-500">
                  {device.managed ? `Pi app ${String(info?.revision || '…').slice(0, 8)} · ${String(info?.os || 'Raspberry Pi OS')} · ${current ? 'Up to date' : info?.revision ? 'Update available' : 'Checking release'}`
                    : 'Remote maintenance commands executed directly on this Raspberry Pi node.'}
                </p>

                {device.managed && info?.https === false && (
                  <p className="mb-3 text-xs text-amber-800">Updates and reboots require an HTTPS hub connection.</p>
                )}
                <div className={`grid grid-cols-1 gap-2.5 ${device.managed ? 'sm:grid-cols-2' : 'sm:grid-cols-3'}`}>
                  <button
                    type="button"
                    disabled={busyAction !== null || maintenanceDisabled || !!liveDevice.maintenance}
                    onClick={() =>
                      handleAction(
                        'update',
                        `Install the tested display update on ${liveDevice.friendly_name}?`,
                      )
                    }
                    className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    {busyAction === 'update' ? 'Updating…' : 'Update now'}
                  </button>

                  {!device.managed && (
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() =>
                      handleAction(
                        'system_update',
                        `Run OS package updates (apt upgrade) and reboot ${liveDevice.friendly_name}?`,
                      )
                    }
                    className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    {busyAction === 'system_update' ? 'Upgrading…' : 'OS Update'}
                  </button>

                  )}
                  <button
                    type="button"
                    disabled={busyAction !== null || maintenanceDisabled || !!liveDevice.maintenance}
                    onClick={() =>
                      handleAction('reboot', `Reboot ${liveDevice.friendly_name} now?`)
                    }
                    className="flex items-center justify-center gap-1.5 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
                  >
                    <Power className="h-3.5 w-3.5" />
                    {busyAction === 'reboot' ? 'Rebooting…' : 'Reboot Node'}
                  </button>
                </div>
              </div>

              {/* Scheduled OS & inky-node Updates Card */}
              <div className="rounded-2xl border border-stone-200 bg-white p-5">
                <div className="mb-3 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="flex items-center gap-2 text-sm font-semibold text-stone-900">
                      <CalendarClock className="h-4 w-4 text-stone-500" />
                      {device.managed ? 'Automatic display updates' : 'Scheduled OS & Node Updates'}
                    </h3>
                    <p className="mt-0.5 text-xs text-stone-500">
                      {device.managed ? 'Install tested app and driver releases during this window. Security patches run separately on the Pi.'
                        : 'Choose when this Pi installs software and system updates.'}
                    </p>
                  </div>
                  <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-stone-700">
                    <input
                      type="checkbox"
                      disabled={maintenanceDisabled}
                      checked={!maintenanceDisabled && autoUpdateEnabled}
                      onChange={(e) => setAutoUpdateEnabled(e.target.checked)}
                      className="h-4 w-4 rounded border-stone-300"
                    />
                    Enabled
                  </label>
                </div>

                <form onSubmit={handleSaveUpdateSchedule} className="space-y-3">
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-stone-600">
                        What to Update
                      </label>
                      <select
                        disabled={device.managed}
                        value={autoUpdateKind}
                        onChange={(e) =>
                          setAutoUpdateKind(e.target.value as 'app' | 'os' | 'both')
                        }
                        className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-stone-900 focus:outline-none"
                      >
                        <option value="both">inky-node + Raspberry Pi OS</option>
                        <option value="os">Raspberry Pi OS only</option>
                        <option value="app">Display app and driver</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-stone-600">
                        Day
                      </label>
                      <select
                        value={autoUpdateDay}
                        onChange={(e) =>
                          setAutoUpdateDay(e.target.value as Device['auto_update_day'])
                        }
                        className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-stone-900 focus:outline-none"
                      >
                        <option value="daily">Every Day</option>
                        <option value="sun">Sunday</option>
                        <option value="mon">Monday</option>
                        <option value="tue">Tuesday</option>
                        <option value="wed">Wednesday</option>
                        <option value="thu">Thursday</option>
                        <option value="fri">Friday</option>
                        <option value="sat">Saturday</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-stone-600">
                        Time (Local)
                      </label>
                      <input
                        type="time"
                        value={autoUpdateTime}
                        onChange={(e) => setAutoUpdateTime(e.target.value)}
                        className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-stone-900 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <div className="text-[11px] text-stone-500">
                      {liveDevice.last_update_at ? (
                        <span>
                          Last scheduled update:{' '}
                          <strong>{new Date(liveDevice.last_update_at).toLocaleString()}</strong> (
                          {liveDevice.last_update_status})
                          {liveDevice.last_update_message
                            ? ` — ${liveDevice.last_update_message}`
                            : ''}
                        </span>
                      ) : (
                        <span>No scheduled updates have run yet.</span>
                      )}
                    </div>
                    <button
                      type="submit"
                      disabled={savingUpdateSchedule || maintenanceDisabled}
                      className="rounded-xl bg-stone-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
                    >
                      {savingUpdateSchedule ? 'Saving…' : 'Save Update Schedule'}
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}

          {tab === 'settings' && (
            <div className="rounded-2xl border border-stone-200 bg-white p-5">
              <form onSubmit={handleSaveSettings} className="space-y-4">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">
                      Friendly Name
                    </label>
                    <input
                      type="text"
                      required
                      value={friendlyName}
                      onChange={(e) => setFriendlyName(e.target.value)}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">
                      Node Address
                    </label>
                    <input
                      type="text"
                      required
                      readOnly={device.managed}
                      value={address}
                      onChange={(e) => setAddress(e.target.value)}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">
                      Resolution
                    </label>
                    <input
                      type="text"
                      required
                      readOnly={device.managed}
                      value={resolution}
                      onChange={(e) => setResolution(e.target.value)}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">
                      Orientation
                    </label>
                    <select
                      value={orientation}
                      onChange={(e) => setOrientation(e.target.value as 'landscape' | 'portrait')}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                    >
                      <option value="landscape">Landscape</option>
                      <option value="portrait">Portrait</option>
                    </select>
                  </div>
                </div>

                {!device.managed && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-600">
                    Node API Token {liveDevice.has_token ? '(configured — leave blank to keep)' : '(optional)'}
                  </label>
                  <input
                    type="password"
                    value={apiToken}
                    onChange={(e) => setApiToken(e.target.value)}
                    placeholder={liveDevice.has_token ? '••••••••••••' : 'Bearer token if enabled on node'}
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                  />
                </div>

                )}
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-600">Badge Color</label>
                  <div className="flex gap-2">
                    {COLORS.map((c) => (
                      <button
                        key={c}
                        type="button"
                        onClick={() => setColor(c)}
                        className={`h-6 w-6 rounded-full ${
                          color === c ? 'ring-2 ring-stone-900 ring-offset-2' : ''
                        }`}
                        style={{ backgroundColor: c }}
                      />
                    ))}
                  </div>
                </div>

                <div className="flex items-center justify-between pt-2">
                  <button
                    type="button"
                    onClick={handleDelete}
                    className="flex items-center gap-1.5 rounded-xl border border-red-200 px-3 py-2 text-xs font-medium text-red-600 hover:bg-red-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Remove Display
                  </button>
                  <button
                    type="submit"
                    disabled={savingSettings}
                    className="rounded-xl bg-stone-900 px-4 py-2 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
                  >
                    {savingSettings ? 'Saving…' : 'Save Changes'}
                  </button>
                </div>
              </form>
            </div>
          )}

          {tab === 'logs' && (
            <div className="rounded-2xl border border-stone-200 bg-white p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-stone-900">Node Logs</h3>
                <button
                  type="button"
                  onClick={() => logsQuery.refetch()}
                  className="flex items-center gap-1 text-xs font-medium text-stone-600 hover:text-stone-900"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${logsQuery.isFetching ? 'animate-spin' : ''}`} />
                  Refresh
                </button>
              </div>
              {logsQuery.isLoading ? (
                <div className="py-10 text-center text-xs text-stone-500">Loading logs…</div>
              ) : logsQuery.error ? (
                <div className="rounded-xl bg-red-50 p-3 text-xs text-red-700">
                  {(logsQuery.error as Error).message}
                </div>
              ) : logsQuery.data?.supported ? (
                <pre className="max-h-96 overflow-auto rounded-xl bg-stone-950 p-4 font-mono text-[11px] leading-relaxed text-stone-200">
                  {logsQuery.data.lines.length > 0
                    ? logsQuery.data.lines.join('\n')
                    : '(No log entries returned)'}
                </pre>
              ) : (
                <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50 px-4 py-8 text-center text-xs text-stone-500">
                  This node does not expose <code>/api/v1/admin/logs</code> yet.
                </div>
              )}
            </div>
          )}

          {tab === 'history' && (
            <div className="rounded-2xl border border-stone-200 bg-white p-5">
              <h3 className="mb-3 text-sm font-semibold text-stone-900">Recent Sends</h3>
              {historyQuery.isLoading ? (
                <div className="py-8 text-center text-xs text-stone-500">Loading history…</div>
              ) : (historyQuery.data?.history.length ?? 0) === 0 ? (
                <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50 py-8 text-center text-xs text-stone-500">
                  No images sent to this display yet.
                </div>
              ) : (
                <div className="divide-y divide-stone-100">
                  {historyQuery.data?.history.map((row) => (
                    <div key={row.id} className="flex items-center justify-between py-2.5 text-xs">
                      <div>
                        <p className="font-medium text-stone-800">
                          {row.content_title || row.message || 'Image push'}
                        </p>
                        {row.status === 'error' && row.content_title && (
                          <p className="text-red-700">{row.message}</p>
                        )}
                        {(row.completed_at || row.sent_at) && (
                          <p className="text-[11px] text-stone-400">
                            {new Date(row.completed_at || row.sent_at!).toLocaleString()}
                          </p>
                        )}
                      </div>
                      <DeliveryStatus status={row.status} />
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
