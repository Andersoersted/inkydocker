import { Notice } from './Feedback'
import { Dialog } from './Dialog'
import { defaultAlbumMinutes } from './PlannerLibrary'
import { hubDate, zoneHint } from '../api/time'
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Globe, Image, Images, X } from 'lucide-react'
import { api, type ContentItem, type Device, type LocalAlbum } from '../api/client'
import { BlockTiming, initialTiming, timingPayload } from './BlockTiming'
import { PhotoSource, type Source } from './PhotoSource'
import { ContentPager, useContentPage } from './ContentPage'

interface ScheduleModalProps {
  devices: Device[]
  preselectedItem?: ContentItem | null
  preselectedAlbum?: LocalAlbum
  deviceId: number | null
  onSelectDisplay: (id: number) => void
  start?: string
  zone?: string
  onClose: () => void
  onCreated: () => void
}

function nextHour(timeZone?: string) {
  const d = new Date(Date.now() + 60 * 60 * 1000)
  return hubDate(d, timeZone) + 'T' + d.toLocaleTimeString('en-GB', { hour: '2-digit', timeZone }) + ':00'
}

const types = [
  ['photo', 'Single photo', Image],
  ['live', 'Webpage or widget', Globe],
  ['playlist', 'Photo Rotation', Images],
] as const

const field = 'mt-1 w-full min-w-0 rounded-xl border border-stone-300 bg-surface px-3 py-2 text-sm text-stone-900 focus:border-action'

export function ScheduleModal({
  devices, preselectedItem, preselectedAlbum, deviceId, onSelectDisplay, start, zone, onClose, onCreated,
}: ScheduleModalProps) {
  const [kind, setKind] = useState<typeof types[number][0]>(
    preselectedAlbum ? 'playlist' : preselectedItem && preselectedItem.kind !== 'photo' ? 'live' : 'photo',
  )
  const active = devices.find(d => d.id === deviceId)
  const [contentId, setContentId] = useState(preselectedItem?.id)
  const [search, setSearch] = useState('')
  const [name, setName] = useState('')
  const [recurrence, setRecurrence] = useState('daily')
  const [timing, setTiming] = useState(() => ({ ...initialTiming(start || nextHour(zone)), limited: true }))
  const [albumMinutes, setAlbumMinutes] = useState(defaultAlbumMinutes)
  const [order, setOrder] = useState<'numeric' | 'shuffle'>('numeric')
  const [refresh, setRefresh] = useState(true)
  const [source, setSource] = useState<Source>({
    mode: preselectedAlbum ? 'immich' : 'all', ids: [], album: preselectedAlbum?.immich_album_id ?? '',
    tag: '', favorites: false,
  })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const rotating = kind === 'playlist'
  const results = useContentPage({ kind, search, enabled: !rotating })
  const selection = useQuery({
    queryKey: ['content', 'item', contentId],
    queryFn: () => api.getContent(contentId!).then(r => r.item),
    enabled: !rotating && !!contentId,
    retry: false,
  })
  // Keep an explicit selection independent of the current search/page.
  // A deleted choice must never silently become another photo.
  const selected = contentId ? (selection.isError ? undefined : selection.data) : results.items[0]
  const choices = selected && !results.items.some(item => item.id === selected.id)
    ? [selected, ...results.items] : results.items
  const picked = rotating && source.mode === 'picked'
  const album = rotating && source.mode === 'immich'
  const repeats = rotating || recurrence === 'interval'
  const rule = rotating ? 'playlist' : timing.limited && !repeats ? 'daily' : recurrence
  const minutes = album ? albumMinutes : timing.minutes
  const canSubmit = active && (!rotating ? !!selected : picked ? source.ids.length > 0 : !album || !!source.album)

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()
    if (!canSubmit || !active || busy) return
    setBusy(true)
    setError('')
    try {
      await api.createSchedule({
        ...timingPayload(timing),
        name: name.trim() || undefined,
        device_id: active.id,
        content_id: rotating ? null : selected?.id,
        rule_type: rule,
        interval_minutes: repeats ? minutes : null,
        playlist_order: rotating ? order : null,
        immich_album_id: album ? source.album : null,
        playlist_content_ids: picked ? source.ids : null,
        playlist_tag: rotating && source.mode === 'all' ? source.tag : null,
        playlist_favorites_only: rotating && !picked && source.favorites,
        refresh_before_send: kind === 'live' && refresh,
      })
      onCreated()
      onClose()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog titleId="schedule-heading" busy={busy} onClose={onClose} className="w-xl">
      <form onSubmit={handleSubmit}
        className="flex max-h-[94dvh] w-full max-w-xl flex-col overflow-hidden rounded-2xl bg-surface text-xs font-medium text-stone-600 shadow-2xl">
        <div className="flex items-center justify-between border-b border-stone-200 px-5 py-3">
          <h2 id="schedule-heading" className="text-lg font-semibold text-stone-900">Advanced schedule</h2>
          <button type="button" aria-label="Close schedule" disabled={busy} onClick={onClose} className="rounded-lg p-2 hover:bg-stone-100">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 overflow-y-auto p-4 sm:p-5">
          <div className="grid grid-cols-3 gap-2">
            {types.map(([key, label, Icon]) => (
              <button type="button" key={key} aria-pressed={kind === key}
                onClick={() => {
                  if (kind !== key) { setContentId(undefined); setSearch('') }
                  setKind(key); setError(''); setRecurrence('daily')
                }}
                className={`flex flex-col items-center justify-center gap-1.5 rounded-full border px-1 py-3 transition ${kind === key
                  ? 'border-action bg-action text-on-action' : 'border-stone-200 text-stone-700 hover:bg-stone-50'}`}>
                <Icon className="h-4 w-4" />
                {label}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-2 gap-3">
            <label className="min-w-0">Target display
              <select required value={active?.id ?? ''} disabled={busy} onChange={e => onSelectDisplay(Number(e.target.value))} className={field}>
                {!active && <option value="" disabled>Choose a display</option>}
                {devices.map(d => <option key={d.id} value={d.id}>{d.friendly_name}</option>)}
              </select>
            </label>
            <label className="min-w-0">Label (optional)
              <input value={name} onChange={e => setName(e.target.value)}
                placeholder={rotating ? 'Afternoon rotation' : selected?.title} className={field} />
            </label>
          </div>
          {!active && <p role="alert" className="text-red-700">{deviceId
            ? 'This display is no longer available. Choose another display.'
            : 'Add a display before creating a schedule.'}</p>}
          {zoneHint(zone) && <p>All times in {zone}.</p>}
          {rotating ? (
            <div className="space-y-3">
              <PhotoSource source={source} onChange={setSource} />
              <fieldset>
                <legend className="mb-1 text-xs font-medium text-stone-600">Photo order</legend>
                <div className="grid grid-cols-2 gap-1 rounded-xl bg-stone-100 p-1">
                  {([['numeric', 'Sequential'], ['shuffle', 'Shuffle']] as const).map(([value, label]) => (
                    <button type="button" key={value} aria-pressed={order === value}
                      onClick={() => setOrder(value)}
                      className={`rounded-lg py-2 text-xs font-medium ${order === value ? 'bg-surface text-stone-900 shadow-sm' : 'text-stone-600 hover:text-stone-900'}`}>
                      {label}
                    </button>
                  ))}
                </div>
              </fieldset>
            </div>
          ) : (
            <div className="space-y-2">
              <input aria-label="Find content" type="search" value={search}
                onChange={e => setSearch(e.target.value)} placeholder="Search titles or tags" className={field} />
              <label className="block">Content to display
                <select required value={selected?.id ?? ''} onChange={e => setContentId(Number(e.target.value))} className={field}>
                  {!selected && <option value="" disabled>Choose an item</option>}
                  {choices.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
                </select>
              </label>
              {selection.isError && <Notice error retry={() => selection.refetch()}>Could not load the selected item.</Notice>}
              {results.error ? <Notice error retry={() => results.retry()}>Could not load content.</Notice> : results.pending
                ? <p>Loading…</p> : !results.items.length && <p>{search
                  ? <>No matching items. <button type="button" className="text-action underline" onClick={() => setSearch('')}>Clear filters</button></>
                  : 'Add content in Library first.'}</p>}
              <ContentPager pager={results.pager} />
            </div>
          )}
          {kind === 'live' && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={refresh} onChange={e => setRefresh(e.target.checked)} />
              Refresh before sending
            </label>
          )}

          {!rotating && (!timing.limited || kind === 'live') && (
            <label className="block">Update display
              <select value={recurrence} className={field} onChange={e => setRecurrence(e.target.value)}>
                <option value="daily">{timing.limited ? 'At the start of the block' : 'Daily'}</option>
                <option value="interval">Every few minutes or hours</option>
                {!timing.limited && (
                  <>
                    <option value="once">One-Time</option>
                    <option value="weekly">Weekly</option>
                    <option value="monthly">Monthly</option>
                  </>
                )}
              </select>
            </label>
          )}
          <BlockTiming value={{ ...timing, minutes }} repeat={repeats} onChange={value => {
            if (value.limited && !timing.limited && (kind === 'photo' || !repeats)) setRecurrence('daily')
            if (album) setAlbumMinutes(value.minutes)
            setTiming(album ? { ...value, minutes: timing.minutes } : value)
          }} />
        </div>

        <div className="border-t border-stone-100 px-5 py-3">
          {error && <p role="alert" className="mb-2 rounded-lg bg-red-50 p-2 text-red-700">{error}</p>}
          <div className="flex flex-wrap justify-end gap-2 text-sm">
            <button type="button" disabled={busy} onClick={onClose} className="rounded-xl px-4 py-2 hover:bg-stone-50">Cancel</button>
            <button type="submit" disabled={busy || !canSubmit}
              className="rounded-full bg-action px-5 py-2.5 text-on-action hover:bg-action-hover disabled:opacity-50">
              {busy ? 'Saving…' : 'Create Schedule'}
            </button>
          </div>
        </div>
      </form>
    </Dialog>
  )
}
