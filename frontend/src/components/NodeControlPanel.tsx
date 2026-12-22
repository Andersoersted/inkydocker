import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  ArrowLeft, CalendarClock, CalendarDays, Cpu, Download, Ellipsis, Eraser,
  History, Images, Monitor, Power, RefreshCw, RotateCw, Settings, Sparkles, Terminal,
  Trash2, Upload,
} from 'lucide-react'
import { useConfirmation } from './Dialog'
import { Connection, DisplayedTitle } from './DisplayBar'
import { PiDetails } from './DisplayWorkspace'
import { localTimestamp } from '../api/time'
import { Notice, useFeedback } from './Feedback'
import { api, type Device, type NodeAction } from '../api/client'
import { useNodeStatus } from '../api/useNodeStatus'
import { DeliveryStatus } from './DeliveryStatus'
import { DisplayFrame } from './DisplayFrame'

interface NodeControlPanelProps {
  device: Device
  onBack: () => void
  onChanged: () => void
  onChooseContent: (id: number) => void
  onViewSchedule: (id: number) => void
}

export const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6']

const tabs = [
  ['overview', 'Overview', Monitor],
  ['pi', 'Pi & updates', Cpu],
  ['settings', 'Settings', Settings],
  ['history', 'Send history', History],
  ['logs', 'Logs', Terminal],
] as const

export function NodeControlPanel({ device, onBack, onChanged, onChooseContent, onViewSchedule }: NodeControlPanelProps) {
  const [tab, setTab] = useState<typeof tabs[number][0]>('overview')
  const [more, setMore] = useState(false)
  const { ask, dialog } = useConfirmation()
  const feedback = useFeedback()
  const [previewReload, setPreviewReload] = useState(0)
  const [previewFailed, setPreviewFailed] = useState(false)
  const [busyAction, setBusyAction] = useState<string | null>(null)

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
  }, [device.id, device.friendly_name, device.address, device.resolution, device.orientation, device.color])

  useEffect(() => {
    setAutoUpdateEnabled(device.auto_update_enabled)
    setAutoUpdateKind(device.auto_update_kind || 'both')
    setAutoUpdateDay(device.auto_update_day || 'sun')
    setAutoUpdateTime(device.auto_update_time || '03:00')
  }, [
    device.id,
    device.auto_update_enabled,
    device.auto_update_kind,
    device.auto_update_day,
    device.auto_update_time,
  ])

  const statusQuery = useNodeStatus(device)

  const logsQuery = useQuery({
    queryKey: ['node-logs', device.id],
    queryFn: () => api.getNodeLogs(device.id, 120),
    enabled: tab === 'logs',
  })

  const historyQuery = useQuery({
    queryKey: ['node-history', device.id],
    queryFn: () => api.deviceHistory(device.id),
    enabled: tab === 'history', retry: 1,
  })

  const liveDevice = device.managed ? device : (statusQuery.data?.device ?? device)
  const isOnline = liveDevice.online
  const info = statusQuery.data?.info
  const maintenanceDisabled = device.managed && info?.https !== true
  const current = !!info?.revision && info.revision === info.available_revision
  const name = '“' + liveDevice.friendly_name + '”'
  const when = device.managed && !isOnline ? 'when it reconnects' : 'now'

  function refresh() {
    setPreviewFailed(false)
    setPreviewReload(Date.now())
    void statusQuery.refetch()
    if (tab === 'history') void historyQuery.refetch()
    if (tab === 'logs') void logsQuery.refetch()
    onChanged()
  }

  function confirmAction(action: NodeAction) {
    const check = device.managed && current
    const actions = {
      update: {
        question: check ? `Check for updates on ${name}?` : `Update ${name} ${when}?`,
        detail: check ? 'The installed software matches the current release.'
          : device.managed ? 'The display app will restart. The current image will stay on screen.' : undefined,
        action: check ? 'Check for updates' : isOnline || !device.managed ? 'Update now' : 'Queue update',
      },
      reboot: { question: `Restart the Pi for ${name} ${when}?`, detail: 'The display will be offline briefly.', action: 'Restart Pi' },
      system_update: { question: `Update Raspberry Pi OS on ${name}?`, detail: 'The Pi will install system packages and restart.', action: 'Update OS' },
      clear: { question: `Clear ${name} ${when}?`, detail: 'The screen will turn white. Your photos will stay in Library.', action: 'Clear screen', destructive: true },
      test: { question: `Show the info card on ${name} ${when}?`, detail: 'This will replace the image on the display.', action: 'Show info card' },
    }
    ask({ ...actions[action], proceed: () => handleAction(action) })
  }

  async function handleAction(action: NodeAction) {
    setBusyAction(action)
    feedback.clear()
    try {
      const res = await api.runNodeAction(device.id, action)
      const msg =
        (typeof res.result?.message === 'string' && res.result.message) ||
        `Action '${action}' completed.`
      feedback.success(msg)
      if (!device.managed && (action === 'clear' || action === 'test')) {
        setPreviewFailed(false)
        setPreviewReload(Date.now())
      }
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      feedback.failure(err)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleFlipOrientation() {
    const next = liveDevice.orientation === 'landscape' ? 'portrait' : 'landscape'
    setBusyAction('orientation')
    feedback.clear()
    try {
      await api.updateDevice(device.id, { orientation: next, sync_remote: true })
      feedback.success(`Orientation switched to ${next}.`)
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      feedback.failure(err)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleDirectUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setBusyAction('upload')
    feedback.clear()
    try {
      await api.uploadDirectToNode(device.id, file)
      feedback.success(device.managed ? 'Queued for ' + liveDevice.friendly_name : `Sent "${file.name}" to ${liveDevice.friendly_name}.`)
      if (!device.managed) {
        setPreviewFailed(false)
        setPreviewReload(Date.now())
      }
      if (!device.managed) void statusQuery.refetch()
      if (tab === 'history') historyQuery.refetch()
      onChanged()
    } catch (err) {
      feedback.failure(err)
    } finally {
      setBusyAction(null)
    }
  }

  async function handleSaveSettings(e: React.FormEvent) {
    e.preventDefault()
    setSavingSettings(true)
    feedback.clear()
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
      feedback.success('Display settings saved.')
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      feedback.failure(err)
    } finally {
      setSavingSettings(false)
    }
  }

  async function handleSaveUpdateSchedule(e: React.FormEvent) {
    e.preventDefault()
    setSavingUpdateSchedule(true)
    feedback.clear()
    try {
      await api.updateDevice(device.id, {
        auto_update_enabled: autoUpdateEnabled,
        auto_update_kind: autoUpdateKind,
        auto_update_day: autoUpdateDay,
        auto_update_time: autoUpdateTime,
      })
      feedback.success(
        autoUpdateEnabled
          ? `Scheduled updates saved (${autoUpdateDay} at ${autoUpdateTime}).`
          : 'Scheduled updates disabled.',
      )
      statusQuery.refetch()
      onChanged()
    } catch (err) {
      feedback.failure(err)
    } finally {
      setSavingUpdateSchedule(false)
    }
  }

  function handleDelete() {
    ask({
      question: `Remove ${name} from InkyDocker?`, destructive: true, action: 'Remove display',
      proceed: async () => {
        try {
          await api.deleteDevice(device.id)
          onChanged()
          onBack()
        } catch (error) { feedback.failure(error) }
      },
    })
  }

  const busy = busyAction !== null
  const frameVersion = liveDevice.last_sent_at ? Date.parse(liveDevice.last_sent_at) : 0
  const url = api.getNodePreviewUrl(device.id, frameVersion) + (previewReload ? '&reload=' + previewReload : '')
  const preview = !previewFailed && (!device.managed || liveDevice.last_sent_at)
    ? { url, title: 'Current e-ink screen',
        hardware: true, onError: device.managed ? undefined : () => setPreviewFailed(true) }
    : undefined
  return (
    <div className="mx-auto max-w-5xl space-y-4">
      {dialog}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <button type="button" className="control size-11 shrink-0" aria-label="Back to Displays" onClick={onBack}><ArrowLeft /></button>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-3">
              <h1 className="text-xl font-semibold wrap-anywhere sm:text-2xl">{liveDevice.friendly_name}</h1>
              <Connection device={liveDevice} />
            </div>
            <p className="text-sm text-stone-500">{liveDevice.resolution.replace('x', ' × ')} · <span className="capitalize">{liveDevice.orientation}</span></p>
          </div>
        </div>
        <button type="button" aria-label="Refresh" onClick={refresh} className="control min-w-11 shrink-0"
          disabled={statusQuery.isFetching || historyQuery.isFetching || logsQuery.isFetching}>
          <RefreshCw className={statusQuery.isFetching ? 'animate-spin' : ''} /><span className="hidden sm:inline">Refresh</span>
        </button>
      </div>
      <div role="group" aria-label="Display sections"
        className={'switches grid-cols-2 ' + (device.managed ? 'sm:grid-cols-4' : 'sm:grid-cols-5')}>
        {tabs.filter(([key]) => !device.managed || key !== 'logs').map(([key, label, Icon]) =>
          <button type="button" key={key} aria-pressed={tab === key} className="control"
            onClick={() => { setTab(key); setMore(false); feedback.clear() }}>
            <Icon /> {label}
          </button>)}
      </div>
      {feedback.message}
      {(statusQuery.isError || statusQuery.data?.error) &&
        <Notice error retry={refresh}>{statusQuery.data?.error || 'Could not load Pi status.'}</Notice>}
      {liveDevice.maintenance && <Notice>{liveDevice.maintenance === 'reboot' ? 'Restart' : 'Update'} {liveDevice.maintenance_status}</Notice>}
      {tab === 'overview' && <>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-[1.35fr_1fr_1fr_.85fr]">
          <button type="button" className="control primary" onClick={() => onChooseContent(device.id)}><Images /> Choose content</button>
          <button type="button" className="control" onClick={() => onViewSchedule(device.id)}><CalendarDays /> Schedule</button>
          <input ref={fileInputRef} type="file" accept="image/*" onChange={handleDirectUpload} hidden />
          <button type="button" className="control" disabled={busy} onClick={() => fileInputRef.current?.click()}
            title="Send a file without adding it to Library"><Upload /> {busyAction === 'upload' ? 'Sending…' : 'Send once'}</button>
          <button type="button" className="control" aria-expanded={more} onClick={() => setMore(!more)}><Ellipsis /> More</button>
        </div>
        {more && <div className="grid gap-2 sm:grid-cols-3">
          <button type="button" disabled={busy} onClick={handleFlipOrientation} className="control">
            <RotateCw /> Flip to {liveDevice.orientation === 'landscape' ? 'portrait' : 'landscape'}
          </button>
          <button type="button" disabled={busy} onClick={() => confirmAction('test')} className="control"><Sparkles /> Show info card</button>
          <button type="button" disabled={busy} onClick={() => confirmAction('clear')} className="control danger"><Eraser /> Clear screen</button>
        </div>}
        <figure className="managed-frame overflow-hidden rounded-2xl border border-stone-200 bg-surface">
          <figcaption className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 sm:px-5">
            <div className="min-w-0">
              <h2 className="font-semibold">{device.managed ? 'Last confirmed image' : preview ? 'Display preview' : 'Last sent'}</h2>
              <div className="flex flex-wrap gap-x-1 text-sm text-stone-500">
                <DisplayedTitle device={liveDevice} />
                {liveDevice.last_sent_at && <span>· {localTimestamp(liveDevice.last_sent_at)}</span>}
              </div>
            </div>
            <div role="status" className="flex flex-wrap items-center gap-2 text-sm text-stone-600">
              <DeliveryStatus status={liveDevice.delivery_status} />
              {liveDevice.delivery_status === 'error'
                ? <button type="button" className="text-action underline" onClick={() => setTab('history')}>See send history</button>
                : liveDevice.frame_pending && 'Waiting for display confirmation…'}
            </div>
          </figcaption>
          <DisplayFrame device={liveDevice} preview={preview} />
        </figure>
      </>}
      {tab === 'pi' && (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2"><PiDetails device={liveDevice} status={statusQuery.data} /></div>
          {/* Pi software Card */}
          <div className="rounded-2xl border border-stone-200 bg-surface p-5">
            <h3 className="mb-1 text-sm font-semibold text-stone-900">Pi software</h3>
            <p className="mb-4 text-xs text-stone-500">
              {device.managed ? current ? 'Up to date' : info?.revision ? 'Update available' : 'Checking release…'
                : 'Manage software on this Raspberry Pi.'}
            </p>

            {device.managed && info?.https === false && (
              <p className="mb-3 text-xs text-amber-800">Updates and reboots require an HTTPS hub connection.</p>
            )}
            <div className={`grid grid-cols-1 gap-2.5 ${device.managed ? 'sm:grid-cols-2' : 'sm:grid-cols-3'}`}>
              <button
                type="button"
                disabled={busyAction !== null || maintenanceDisabled || !!liveDevice.maintenance}
                onClick={() => confirmAction('update')}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" />
                {busyAction === 'update' ? 'Checking…' : device.managed && current ? 'Check for updates' : device.managed && !isOnline ? 'Queue update' : 'Update now'}
              </button>

              {!device.managed && (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => confirmAction('system_update')}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                {busyAction === 'system_update' ? 'Upgrading…' : 'OS Update'}
              </button>

              )}
              <button
                type="button"
                disabled={busyAction !== null || maintenanceDisabled || !!liveDevice.maintenance}
                onClick={() => confirmAction('reboot')}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
              >
                <Power className="h-3.5 w-3.5" />
                {busyAction === 'reboot' ? 'Restarting…' : 'Restart Pi'}
              </button>
            </div>
          </div>

          {/* Scheduled OS & inky-node Updates Card */}
          <div className="rounded-2xl border border-stone-200 bg-surface p-5">
            <div className="mb-3 flex items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-stone-900">
                  <CalendarClock className="h-4 w-4 text-stone-500" />
                  {device.managed ? 'Automatic display updates' : 'Automatic Pi updates'}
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
                  <label htmlFor="display-what-to-update" className="mb-1 block text-[11px] font-medium text-stone-600">
                    What to Update
                  </label>
                  <select id="display-what-to-update"
                    disabled={device.managed}
                    value={autoUpdateKind}
                    onChange={(e) =>
                      setAutoUpdateKind(e.target.value as 'app' | 'os' | 'both')
                    }
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-action focus:outline-none"
                  >
                    <option value="both">inky-node + Raspberry Pi OS</option>
                    <option value="os">Raspberry Pi OS only</option>
                    <option value="app">Display app and driver</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="display-day" className="mb-1 block text-[11px] font-medium text-stone-600">
                    Day
                  </label>
                  <select id="display-day"
                    value={autoUpdateDay}
                    onChange={(e) =>
                      setAutoUpdateDay(e.target.value as Device['auto_update_day'])
                    }
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-action focus:outline-none"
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
                  <label htmlFor="display-update-time" className="mb-1 block text-[11px] font-medium text-stone-600">
                    Time (hub time)
                  </label>
                  <input id="display-update-time"
                    type="time"
                    value={autoUpdateTime}
                    onChange={(e) => setAutoUpdateTime(e.target.value)}
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-xs focus:border-action focus:outline-none"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <div className="text-[11px] text-stone-500">
                  {liveDevice.last_update_at ? (
                    <span>
                      Last update check:{' '}
                      <strong>{localTimestamp(liveDevice.last_update_at)}</strong> (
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
                  className="rounded-xl bg-action px-3.5 py-2 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
                >
                  {savingUpdateSchedule ? 'Saving…' : 'Save Update Schedule'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {tab === 'settings' && (
        <div className="rounded-2xl border border-stone-200 bg-surface p-5">
          <form onSubmit={handleSaveSettings} className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="display-friendly-name" className="mb-1 block text-xs font-medium text-stone-600">
                  Friendly Name
                </label>
                <input id="display-friendly-name"
                  type="text"
                  required
                  value={friendlyName}
                  onChange={(e) => setFriendlyName(e.target.value)}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <div>
                <label htmlFor="display-address" className="mb-1 block text-xs font-medium text-stone-600">
                  Display address
                </label>
                <input id="display-address"
                  type="text"
                  required
                  readOnly={device.managed}
                  value={address}
                  onChange={(e) => setAddress(e.target.value)}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <div>
                <label htmlFor="display-resolution" className="mb-1 block text-xs font-medium text-stone-600">
                  Resolution
                </label>
                <input id="display-resolution"
                  type="text"
                  required
                  readOnly={device.managed}
                  value={resolution}
                  onChange={(e) => setResolution(e.target.value)}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <div>
                <label htmlFor="display-orientation" className="mb-1 block text-xs font-medium text-stone-600">
                  Orientation
                </label>
                <select id="display-orientation"
                  value={orientation}
                  onChange={(e) => setOrientation(e.target.value as 'landscape' | 'portrait')}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                >
                  <option value="landscape">Landscape</option>
                  <option value="portrait">Portrait</option>
                </select>
              </div>
            </div>

            {!device.managed && (
            <div>
              <label htmlFor="display-api-token" className="mb-1 block text-xs font-medium text-stone-600">
                API token {liveDevice.has_token ? '(configured — leave blank to keep)' : '(optional)'}
              </label>
              <input id="display-api-token"
                type="password"
                value={apiToken}
                onChange={(e) => setApiToken(e.target.value)}
                placeholder={liveDevice.has_token ? '••••••••••••' : 'Bearer token if enabled on display'}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>

            )}
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Badge Color</label>
              <div className="flex flex-wrap gap-2">
                {COLORS.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setColor(c)}
                    aria-label={'Badge color ' + c} aria-pressed={color === c}
                    className={`h-7 w-7 rounded-full ${
                      color === c ? 'ring-2 ring-stone-900 ring-offset-2' : ''
                    }`}
                    style={{ backgroundColor: c }}
                  />
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
              <button
                type="button"
                onClick={handleDelete}
                className="flex items-center gap-1.5 rounded-xl border border-red-200 px-3 py-2 text-xs font-medium text-red-600 hover:bg-red-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Remove display
              </button>
              <button
                type="submit"
                disabled={savingSettings}
                className="rounded-xl bg-action px-4 py-2 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
              >
                {savingSettings ? 'Saving…' : 'Save Changes'}
              </button>
            </div>
          </form>
        </div>
      )}

      {tab === 'logs' && (
        <div className="rounded-2xl border border-stone-200 bg-surface p-5">
          <h3 className="mb-3 text-sm font-semibold">Pi logs</h3>
          {logsQuery.isLoading ? (
            <div className="py-10 text-center text-xs text-stone-500">Loading logs…</div>
          ) : logsQuery.error ? (
            <Notice error retry={() => logsQuery.refetch()}>{logsQuery.error.message}</Notice>
          ) : logsQuery.data?.supported ? (
            <pre className="max-h-96 overflow-auto rounded-xl bg-stone-950 p-4 font-mono text-[11px] leading-relaxed text-slate-200">
              {logsQuery.data.lines.length > 0
                ? logsQuery.data.lines.join('\n')
                : '(No log entries returned)'}
            </pre>
          ) : (
            <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50 px-4 py-8 text-center text-xs text-stone-500">
              This display does not expose <code>/api/v1/admin/logs</code> yet.
            </div>
          )}
        </div>
      )}

      {tab === 'history' && (
        <div className="rounded-2xl border border-stone-200 bg-surface p-5">
          <h3 className="mb-3 text-sm font-semibold text-stone-900">Send history</h3>
          {historyQuery.isLoading ? (
            <div className="py-8 text-center text-xs text-stone-500">Loading history…</div>
          ) : historyQuery.isError ? (
            <Notice error retry={() => historyQuery.refetch()}>Could not load send history.</Notice>
          ) : (historyQuery.data?.history.length ?? 0) === 0 ? (
            <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50 py-8 text-center text-xs text-stone-500">
              No images sent to this display yet.
            </div>
          ) : (
            <div className="divide-y divide-stone-100">
              {historyQuery.data?.history.map((row) => (
                <div key={row.id} className="flex items-center justify-between gap-3 py-2.5 text-sm wrap-anywhere">
                  <div>
                    <p className="font-medium text-stone-800">
                      {row.content_title || row.message || 'Image push'}
                    </p>
                    {device.managed && row.content_title && row.message && row.message !== row.content_title &&
                      row.status !== 'error' && <p className="text-stone-600">{row.message}</p>}
                    {row.status === 'error' && row.content_title && (
                      <p className="text-red-700">{row.message}</p>
                    )}
                    {(row.completed_at || row.sent_at) && (
                      <p className="text-[11px] text-stone-400">
                        {localTimestamp(row.completed_at || row.sent_at!)}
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
  )
}
