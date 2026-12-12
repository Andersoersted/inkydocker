import { useEffect, useState } from 'react'
import { X } from 'lucide-react'
import { api, type ContentItem, type Device, type ImmichSubscription } from '../api/client'

interface ScheduleModalProps {
  devices: Device[]
  items: ContentItem[]
  preselectedItem?: ContentItem | null
  preselectedDeviceId?: number | null
  onClose: () => void
  onCreated: () => void
}

function defaultLocalDateTime(): string {
  const d = new Date(Date.now() + 60 * 60 * 1000)
  d.setMinutes(0, 0, 0)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`
}

export function ScheduleModal({
  devices,
  items,
  preselectedItem,
  preselectedDeviceId,
  onClose,
  onCreated,
}: ScheduleModalProps) {
  const [name, setName] = useState(preselectedItem ? preselectedItem.title : '')
  const [deviceId, setDeviceId] = useState<number>(
    preselectedDeviceId ?? devices[0]?.id ?? 0,
  )
  const [ruleType, setRuleType] = useState<
    'once' | 'daily' | 'weekly' | 'monthly' | 'interval' | 'playlist'
  >('daily')
  const [contentId, setContentId] = useState<number>(
    preselectedItem?.id ?? items[0]?.id ?? 0,
  )
  const [nextRunAt, setNextRunAt] = useState(defaultLocalDateTime())
  const [intervalMinutes, setIntervalMinutes] = useState(120)
  const [albumId, setAlbumId] = useState('')
  const [playlistTag, setPlaylistTag] = useState('')
  const [favoritesOnly, setFavoritesOnly] = useState(false)
  const [refreshBeforeSend, setRefreshBeforeSend] = useState(true)
  const [immichSubs, setImmichSubs] = useState<ImmichSubscription[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .listImmichSubscriptions()
      .then((res) => setImmichSubs(res.subscriptions.filter(sub => sub.enabled)))
      .catch(() => {})
  }, [])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.createSchedule({
        name: name.trim() || undefined,
        device_id: deviceId,
        content_id: ruleType === 'playlist' ? null : contentId,
        rule_type: ruleType,
        next_run_at: nextRunAt,
        interval_minutes:
          ruleType === 'interval' || ruleType === 'playlist' ? intervalMinutes : null,
        immich_album_id: ruleType === 'playlist' && albumId ? albumId : null,
        playlist_tag: ruleType === 'playlist' && !albumId ? playlistTag : null,
        playlist_favorites_only: ruleType === 'playlist' ? favoritesOnly : false,
        refresh_before_send: refreshBeforeSend,
      })
      onCreated()
      onClose()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-950/50 p-4 backdrop-blur-xs">
      <div className="max-h-[92vh] w-full max-w-lg overflow-y-auto rounded-2xl bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-stone-200 px-6 py-4">
          <h2 className="text-lg font-semibold text-stone-900">New Schedule Rule</h2>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-100 hover:text-stone-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-6">
          {error && (
            <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700">
              {error}
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Rule Type</label>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  ['once', 'One-Time'],
                  ['daily', 'Daily'],
                  ['weekly', 'Weekly'],
                  ['monthly', 'Monthly'],
                  ['interval', 'Every N Mins'],
                  ['playlist', 'Photo Rotation'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setRuleType(key)}
                  className={`rounded-xl border px-3 py-2 text-xs font-medium transition ${
                    ruleType === key
                      ? 'border-stone-900 bg-stone-900 text-white'
                      : 'border-stone-200 text-stone-700 hover:bg-stone-50'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Target Display</label>
              <select
                required
                value={deviceId}
                onChange={(e) => setDeviceId(Number(e.target.value))}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              >
                {devices.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.friendly_name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Label (optional)</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Morning Weather"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              />
            </div>
          </div>

          {ruleType !== 'playlist' ? (
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Content to Display</label>
              <select
                required
                value={contentId}
                onChange={(e) => setContentId(Number(e.target.value))}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              >
                {items.map((it) => (
                  <option key={it.id} value={it.id}>
                    [{it.kind}] {it.title}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div className="space-y-3 rounded-xl border border-stone-200 bg-stone-50 p-3.5">
              <p className="text-xs font-medium text-stone-700">Photo Rotation Filters</p>
              {immichSubs.length > 0 && (
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-stone-500">
                    Subscribed Immich album
                  </label>
                  <select
                    aria-label="Subscribed Immich album"
                    value={albumId}
                    onChange={(e) => {
                      const val = e.target.value
                      setAlbumId(val)
                      const match = immichSubs.find((s) => s.immich_album_id === val)
                      if (!name.trim() || name === preselectedItem?.title || immichSubs.some(s => name === `${s.name} Rotation`)) {
                        setName(match ? `${match.name} Rotation` : '')
                      }
                    }}
                    className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                  >
                    <option value="">All photos / custom tag…</option>
                    {immichSubs.map((sub) => (
                      <option key={sub.id} value={sub.immich_album_id}>
                        Immich: {sub.name} ({sub.asset_count} photos)
                      </option>
                    ))}
                  </select>
                </div>
              )}
              {albumId ? (
                <p className="text-xs text-stone-600">Add or remove photos in Immich to change this rotation after the next sync.</p>
              ) : (
                <input
                  type="text"
                  value={playlistTag}
                  onChange={(e) => setPlaylistTag(e.target.value)}
                  placeholder="Optional tag filter (e.g. family, immich:Living Room)"
                  className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                />
              )}
              <label className="flex items-center gap-2 text-xs text-stone-700">
                <input
                  type="checkbox"
                  checked={favoritesOnly}
                  onChange={(e) => setFavoritesOnly(e.target.checked)}
                  className="rounded accent-stone-900"
                />
                Only rotate favorited photos
              </label>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Start Date &amp; Time</label>
              <input
                type="datetime-local"
                required
                value={nextRunAt}
                onChange={(e) => setNextRunAt(e.target.value)}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              />
            </div>
            {(ruleType === 'interval' || ruleType === 'playlist') && (
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">
                  Repeat Every (minutes)
                </label>
                <input
                  type="number"
                  min={5}
                  max={10080}
                  aria-label="Repeat every (minutes)"
                  required
                  value={intervalMinutes}
                  onChange={(e) => setIntervalMinutes(Number(e.target.value))}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
                />
              </div>
            )}
          </div>

          {ruleType !== 'playlist' && (
            <label className="flex items-center gap-2 text-xs text-stone-600">
              <input
                type="checkbox"
                checked={refreshBeforeSend}
                onChange={(e) => setRefreshBeforeSend(e.target.checked)}
                className="rounded accent-stone-900"
              />
              Auto-refresh webpage or smart widget right before sending
            </label>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl px-4 py-2 text-sm text-stone-600 hover:bg-stone-100"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy || devices.length === 0}
              className="rounded-xl bg-stone-900 px-5 py-2 text-sm font-medium text-white hover:bg-stone-800 disabled:opacity-50"
            >
              {busy ? 'Saving…' : 'Create Schedule'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
