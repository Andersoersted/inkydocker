import { useRef, useState } from 'react'
import { DayPlanner } from '../components/DayPlanner'
import type { LocalAlbum } from '../api/client'
import {
  Calendar,
  Clock,
  Pause,
  Play,
  Plus,
  Repeat,
  Shuffle,
  SkipForward,
  Trash2,
} from 'lucide-react'
import { blockSummary, initialTiming, BlockTiming, timingPayload, type Timing } from '../components/BlockTiming'
import { api, type Device, type ScheduleRule } from '../api/client'
import { albumLabel, useImmichAlbums } from '../components/ImmichAlbums'

interface SchedulePageProps {
  devices: Device[]
  initialDeviceId?: number
  schedules: ScheduleRule[]
  onOpenNew: (deviceId?: number) => void
  onChanged: () => void
}

function formatDateTime(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

function ruleBadge(rule: ScheduleRule): string {
  if (rule.time_block && rule.rule_type === 'daily') {
    return rule.content_kind === 'photo' ? 'Single photo' : 'Refresh at start'
  }
  if (rule.rule_type === 'playlist' || rule.rule_type === 'interval') {
    const mins = rule.interval_minutes || 60
    const label = mins % 60 === 0 ? `Every ${mins / 60}h` : `Every ${mins}m`
    return rule.rule_type === 'playlist' ? `Photo Rotation · ${label}` : label
  }
  return rule.rule_type.charAt(0).toUpperCase() + rule.rule_type.slice(1)
}

export function SchedulePage(props: SchedulePageProps & {
  onOpenAdd: () => void
  initialAlbum?: LocalAlbum
  onAlbumHandled: () => void
}) {
  const advanced = useRef<HTMLDetailsElement>(null)
  const [expanded, setExpanded] = useState(false)
  const [selected, setSelected] = useState(props.initialDeviceId)
  const displayId = props.devices.find(d => d.id === selected)?.id ?? props.devices[0]?.id
  return <div className="space-y-5">
    <DayPlanner key={displayId} {...props} displayId={displayId} onSelectDisplay={setSelected} onAdvanced={() => {
      setExpanded(true)
      advanced.current?.scrollIntoView({ block: 'start' })
    }} />
    <details ref={advanced} className="scroll-mt-32 text-stone-700" open={expanded}
      onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary className="mb-4 py-2 text-sm font-medium">Advanced schedules{props.schedules.length ? ' (' + props.schedules.length + ')' : ''}</summary>
      {expanded && <AdvancedSchedules key={displayId} {...props} initialDeviceId={displayId} />}
    </details>
  </div>
}

function AdvancedSchedules({ devices, schedules, initialDeviceId, onOpenNew, onChanged }: SchedulePageProps) {
  const { data: albums } = useImmichAlbums(schedules.some(rule => !!rule.immich_album_id))
  const albumSources = new Map(albums?.map(album => [
    album.immich_album_id,
    `${albumLabel(album, albums)} · ${album.asset_count} ${album.asset_count === 1 ? 'photo' : 'photos'}`,
  ]))
  const [display, setDisplay] = useState(initialDeviceId?.toString() ?? '')
  const displays = new Map(devices.map(device => [String(device.id), device.friendly_name]))
  const visible = displays.has(display) ? schedules.filter(r => String(r.device_id) === display) : schedules
  const [edit, setEdit] = useState<{ rule: ScheduleRule; timing: Timing } | null>(null)
  const [editError, setEditError] = useState('')
  const [busyId, setBusyId] = useState<number | null>(null)
  const [toast, setToast] = useState<string | null>(null)

  function showToast(msg: string) {
    setToast(msg)
    setTimeout(() => setToast(null), 3000)
  }

  async function handleRunNow(rule: ScheduleRule) {
    setBusyId(rule.id)
    try {
      const result = await api.runSchedule(rule.id)
      showToast(result.status === 'waiting' ? result.message : `Executed "${rule.name}"`)
      onChanged()
    } catch (e) {
      showToast(`Error: ${(e as Error).message}`)
    } finally {
      setBusyId(null)
    }
  }

  async function saveTiming(event: React.FormEvent) {
    event.preventDefault()
    if (!edit) return
    setBusyId(edit.rule.id)
    try {
      await api.updateSchedule(edit.rule.id, timingPayload(edit.timing))
      setEdit(null)
      onChanged()
      showToast('Schedule timing saved')
    } catch (e) {
      setEditError((e as Error).message)
    } finally {
      setBusyId(null)
    }
  }

  async function handleToggle(rule: ScheduleRule) {
    try {
      await api.updateSchedule(rule.id, { enabled: !rule.enabled })
      onChanged()
    } catch (e) {
      showToast((e as Error).message)
    }
  }

  async function handleSkip(rule: ScheduleRule) {
    await api.skipSchedule(rule.id)
    showToast(`Skipped next run for "${rule.name}"`)
    onChanged()
  }

  async function handleDelete(rule: ScheduleRule) {
    if (!confirm(`Delete schedule "${rule.name}"?`)) return
    await api.deleteSchedule(rule.id)
    onChanged()
  }

  // Group upcoming active rules by next 7 days for visual timeline
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const days = Array.from({ length: 7 }, (_, i) => {
    const d = new Date(today)
    d.setDate(today.getDate() + i)
    return d
  })

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-stone-900">Display plan</h1>
          <p className="text-sm text-stone-500">
            Plan each display in blocks. Between blocks, the last image stays on screen.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onOpenNew(displays.has(display) ? Number(display) : undefined)}
          className="flex items-center gap-2 rounded-xl bg-action px-4 py-2 text-sm font-medium text-on-action hover:bg-action-hover"
        >
          <Plus className="h-4 w-4" />
          New Schedule
        </button>
      </div>

      {toast && (
        <div className="rounded-xl bg-action px-4 py-2.5 text-sm text-on-action">{toast}</div>
      )}

      {edit && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-950/50 p-4">
          <form onSubmit={saveTiming} className="max-h-[92vh] w-full max-w-lg space-y-4 overflow-auto rounded-2xl bg-surface p-6 shadow-2xl">
            <h2 className="font-semibold">Edit timing · {edit.rule.name}</h2>
            <BlockTiming fixed={edit.rule.rule_type !== 'playlist'} repeat={edit.rule.rule_type !== 'daily'} value={edit.timing} onChange={timing => setEdit({ ...edit, timing })} />
            {editError && <p role="alert" className="text-sm text-red-700">{editError}</p>}
            <div className="flex justify-end gap-3 text-sm">
              <button type="button" onClick={() => setEdit(null)}>Cancel</button>
              <button disabled={busyId !== null} className="rounded-xl bg-action px-4 py-2 text-on-action">Save timing</button>
            </div>
          </form>
        </div>
      )}

      {displays.size > 1 && (
        <select aria-label="Filter plan by display" value={display} onChange={e => setDisplay(e.target.value)}
          className="rounded-xl border border-stone-200 bg-surface px-3 py-2 text-sm text-stone-800">
          <option value="">All displays</option>
          {[...displays].map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </select>
      )}

      {/* 7-Day Visual Strip */}
      <div className="rounded-2xl border border-stone-200 bg-surface p-4">
        <div className="mb-3 flex items-center gap-2 text-xs font-semibold tracking-wide text-stone-500 uppercase">
          <Calendar className="h-4 w-4" /> Next 7 days
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
          {days.map((day) => {
            const dayEnd = new Date(day)
            dayEnd.setDate(day.getDate() + 1)
            const dayRules = visible.flatMap((rule) => {
              if (!rule.enabled) return []
              if (rule.time_block) {
                const date = [day.getFullYear(), String(day.getMonth() + 1).padStart(2, '0'), String(day.getDate()).padStart(2, '0')].join('-')
                const block = rule.time_block
                if (date < block.first_date || !block.days.includes((day.getDay() + 6) % 7)) return []
                return [{ ...rule, next_run_at: `${date}T${block.start}` }]
              }
              const first = (rule.first_runs ?? [rule.next_run_at]).find((iso) => {
                const dt = new Date(iso)
                return dt >= day && dt < dayEnd
              })
              return first ? [{ ...rule, next_run_at: first }] : []
            }).sort((a, b) => Date.parse(a.next_run_at) - Date.parse(b.next_run_at))
            const isToday = day.getTime() === today.getTime()
            return (
              <div
                key={day.toISOString()}
                className={`min-h-[110px] rounded-xl border p-2.5 ${
                  isToday ? 'border-stone-900 bg-stone-50' : 'border-stone-200 bg-surface'
                }`}
              >
                <div className="mb-2 flex items-baseline justify-between">
                  <span className="text-xs font-semibold text-stone-900">
                    {day.toLocaleDateString(undefined, { weekday: 'short' })}
                  </span>
                  <span className="text-[11px] text-stone-400">
                    {day.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                  </span>
                </div>
                <div className="space-y-1.5">
                  {dayRules.map((r) => (
                    <div
                      key={r.id}
                      className="rounded-lg px-2 py-1 text-[11px] font-medium text-white"
                      style={{ backgroundColor: r.device_color || '#3b82f6' }}
                    >
                      <div className="truncate">{r.name}</div>
                      <div className="truncate text-[10px] opacity-90">{r.device_name}</div>
                      <div className="text-[10px] opacity-85">
                        {r.time_block ? `${r.time_block.start}–${r.time_block.end}` : new Date(r.next_run_at).toLocaleTimeString(undefined, {
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </div>
                    </div>
                  ))}
                  {dayRules.length === 0 && (
                    <p className="text-[11px] text-stone-500">Keep last image</p>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Rules List */}
      {visible.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-stone-300 bg-surface py-14 text-center">
          <Clock className="mb-3 h-9 w-9 text-stone-300" />
          <p className="text-sm font-medium text-stone-700">No schedule rules yet</p>
          <p className="mt-1 text-xs text-stone-500">
            Try scheduling a morning weather widget or a rotating photo playlist.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {visible.map((rule) => (
            <div
              key={rule.id}
              className={`flex flex-wrap items-center justify-between gap-4 rounded-2xl border bg-surface p-4 transition ${
                rule.enabled ? 'border-stone-200' : 'border-stone-200 opacity-60'
              }`}
            >
              <div className="flex min-w-0 items-center gap-4">
                <div className="relative h-14 w-20 shrink-0 overflow-hidden rounded-xl border border-stone-200 bg-stone-100">
                  {rule.content_thumbnail ? (
                    <img
                      src={rule.content_thumbnail}
                      alt={rule.name}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-stone-400">
                      <Shuffle className="h-5 w-5" />
                    </div>
                  )}
                  <span
                    className="absolute bottom-1 left-1 h-2.5 w-2.5 rounded-full ring-2 ring-white"
                    style={{ backgroundColor: rule.device_color }}
                  />
                </div>
                <div className="min-w-0 break-words">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-stone-900">{rule.name}</h3>
                    <span className="inline-flex items-center gap-1 rounded-lg bg-stone-100 px-2 py-0.5 text-[11px] font-medium text-stone-700">
                      <Repeat className="h-3 w-3" /> {ruleBadge(rule)}
                    </span>
                    <span className="text-xs text-stone-500">→ {rule.device_name}</span>
                  </div>
                  {rule.immich_album_id && albums && (
                    <p className="mt-1 text-xs text-stone-600">
                      Immich · {albumSources.get(rule.immich_album_id) ?? 'Subscription inactive'}
                      {rule.playlist_favorites_only && ' · Favorites only'}
                    </p>
                  )}
                  {rule.time_block && <p className="mt-1 text-xs text-stone-700">{blockSummary(rule)}</p>}
                  <p className="mt-1 text-xs text-stone-500">
                    Next run: <strong className="text-stone-700">{formatDateTime(rule.next_run_at)}</strong>
                    {rule.last_status && (
                      <span
                        className={`ml-3 ${
                          rule.last_status === 'success' ? 'text-emerald-600' : rule.last_status === 'waiting' ? 'text-stone-600' : 'text-red-600'
                        }`}
                      >
                        Last: {rule.last_status} {rule.last_message ? `(${rule.last_message})` : ''}
                      </span>
                    )}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                {(rule.time_block || rule.rule_type === 'playlist') && (
                  <button type="button" className="rounded-xl border border-stone-200 px-3 py-1.5 text-xs hover:bg-stone-50"
                    onClick={() => {
                      setEditError('')
                      setEdit({ rule, timing: initialTiming(rule.next_run_at.slice(0, 16), rule) })
                    }}>
                    Edit timing
                  </button>
                )}
                <button
                  type="button"
                  disabled={busyId === rule.id}
                  onClick={() => handleRunNow(rule)}
                  title="Run now"
                  className="flex items-center gap-1 rounded-xl bg-action px-3 py-1.5 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" /> Run Now
                </button>
                {rule.rule_type !== 'once' && (
                  <button
                    type="button"
                    onClick={() => handleSkip(rule)}
                    title="Skip next occurrence"
                    className="rounded-xl border border-stone-200 p-1.5 text-stone-600 hover:bg-stone-100"
                  >
                    <SkipForward className="h-4 w-4" />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => handleToggle(rule)}
                  title={rule.enabled ? 'Pause' : 'Resume'}
                  className="rounded-xl border border-stone-200 p-1.5 text-stone-600 hover:bg-stone-100"
                >
                  {rule.enabled ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(rule)}
                  title="Delete"
                  className="rounded-xl border border-stone-200 p-1.5 text-stone-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
