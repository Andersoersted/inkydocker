import { useState } from 'react'
import { Dialog } from './Dialog'
import { defaultAlbumMinutes } from './PlannerLibrary'
import { PhotoSource, type Source } from './PhotoSource'
import { zoneHint } from '../api/time'
import { Images, ListOrdered, Shuffle, X } from 'lucide-react'
import { api, type DayPlan, type Device, type PlanSlot } from '../api/client'

export const dayNames = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
export function weekday(date: string) {
  return (new Date(date + 'T12:00Z').getUTCDay() + 6) % 7
}

export function dateLabel(date: string, options: Intl.DateTimeFormatOptions) {
  return new Date(date + 'T12:00Z').toLocaleDateString('en-GB', { ...options, timeZone: 'UTC' })
}

export function cadence(minutes: number) {
  return minutes % 60 ? minutes + ' min' : minutes === 60 ? '1 hour' : minutes / 60 + ' hours'
}

/** Reads naturally after “every”: “every hour”, “every 3 hours”. */
export const interval = (minutes: number) => minutes === 60 ? 'hour' : cadence(minutes)

export type Edit = { date: string; plan?: DayPlan } & (
  | { kind: 'slot'; slot: PlanSlot; index: number; replace?: boolean }
  | { kind: 'repeat' | 'restore' }
)

const field = 'mt-1.5 block min-h-11 w-full rounded-xl border border-stone-300 bg-surface px-3 py-2 text-base text-stone-900'
const choice = 'flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-lg border border-stone-200 px-1 text-sm font-medium hover:border-action aria-pressed:border-action aria-pressed:bg-tint aria-pressed:text-action'

export function PlanEditor({ edit, device, now, zone, onClose, onSaved, onAdvanced }: {
  onAdvanced?: (start: string) => void
  edit: Edit; device: Device; now: string; zone: string; onClose: () => void; onSaved: (repeated?: boolean, start?: string) => void
}) {
  const { date, plan } = edit
  const [slot, setSlot] = useState(edit.kind === 'slot' ? edit.slot : null)
  const [repeatWeekly, setRepeatWeekly] = useState(false)
  const [days, setDays] = useState(() =>
    plan?.weekdays.length ? plan.weekdays : [weekday(date)],
  )
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [custom, setCustom] = useState(false)
  const slots = plan?.slots ?? []
  const localPlaylist = !!slot && !slot.album && (slot.playlist_all === true || Array.isArray(slot.photo_ids))
  const rotatingSlot = !!slot && (Boolean(slot.album) || localPlaylist)
  const liveSlot = !!slot && !rotatingSlot && (slot.kind === 'widget' || slot.kind === 'webpage')
  const adding = edit.kind === 'slot' && edit.index < 0
  const following = edit.kind === 'slot' && slot
    ? slots.find((x, i) => i !== edit.index && x.start > slot.start) : undefined
  const clearing = edit.kind === 'repeat' && !slots.length
  const slotSource: Source = {
    mode: slot?.album ? 'immich' : Array.isArray(slot?.photo_ids) ? 'picked' : 'all',
    album: slot?.album ?? '',
    ids: slot?.photo_ids ?? [],
    tag: slot?.playlist_tag ?? '',
    favorites: Boolean(slot?.playlist_favorites_only),
  }
  const missingSource = localPlaylist && (
    (Array.isArray(slot?.photo_ids) && slot.photo_ids.length === 0)
  )
  const action = clearing ? 'Clear selected days' : edit.kind === 'repeat' ? 'Repeat weekly' : edit.kind === 'restore' ? 'Restore plan'
    : repeatWeekly ? (adding ? 'Add & repeat' : 'Save & repeat')
      : adding ? 'Add to day' : edit.kind === 'slot' && edit.replace ? 'Replace' : 'Save changes'

  function updateLocalSource(nextSource: Source) {
    if (!slot) return
    if (nextSource.mode === 'immich') {
      setSlot({
        ...slot,
        album: nextSource.album || null,
        photo_ids: null,
        playlist_all: false,
        playlist_tag: null,
        playlist_favorites_only: false,
        minutes: slot.minutes ?? defaultAlbumMinutes,
        order: slot.order ?? 'numeric',
      })
    } else if (nextSource.mode === 'picked') {
      setSlot({
        ...slot,
        album: null,
        photo_ids: nextSource.ids,
        playlist_all: false,
        playlist_tag: null,
        playlist_favorites_only: false,
        title: nextSource.ids.length ? `Rotation · ${nextSource.ids.length} ${nextSource.ids.length === 1 ? 'photo' : 'photos'}` : 'Rotate library photos',
        minutes: slot.minutes ?? defaultAlbumMinutes,
        order: slot.order ?? 'numeric',
      })
    } else {
      const tag = nextSource.tag.trim()
      setSlot({
        ...slot,
        album: null,
        photo_ids: null,
        playlist_all: true,
        playlist_tag: tag || null,
        playlist_favorites_only: nextSource.favorites,
        title: tag ? `Photos · #${tag}` : nextSource.favorites ? 'Favorite photos' : 'All photos',
        minutes: slot.minutes ?? defaultAlbumMinutes,
        order: slot.order ?? 'numeric',
      })
    }
  }

  async function save(remove = false) {
    if (pending) return
    const next = slots.slice()
    if (edit.kind === 'slot' && slot) {
      if (!adding) next.splice(edit.index, 1)
      if (!remove) {
        if (next.some(x => x.start === slot.start)) {
          setError('There is already an item at ' + slot.start + '. Pick another time.')
          return
        }
        next.push(slot)
      }
    }
    const repeating = edit.kind === 'repeat' || (edit.kind === 'slot' && repeatWeekly)
    setPending(true)
    try {
      await api.saveDay(device.id, {
        date, previous: plan?.id ?? null, restore: edit.kind === 'restore',
        slots: next, weekdays: repeating ? days : [],
      })
      onSaved(repeating, remove ? undefined : slot?.start)
    } catch (e) {
      setError((e as Error).message)
      setPending(false)
    }
  }

  return <Dialog titleId="plan-editor-name" onClose={onClose} busy={pending} className="max-h-[92dvh] w-[460px] overflow-y-auto p-5">
    <form className="space-y-5" onSubmit={event => { event.preventDefault(); void save() }}>
      <div className="flex items-start gap-3">
        {slot && (slot.thumbnail ? <img alt="" src={slot.thumbnail} className="h-12 w-16 shrink-0 rounded-lg object-cover" /> : <Images />)}
        <div className="min-w-0 flex-1">
          <h2 id="plan-editor-name" className="text-lg font-semibold wrap-anywhere">{slot?.title ?? (clearing ? 'Clear weekly plan?' : edit.kind === 'repeat' ? 'Repeat this day' : 'Restore the weekly plan?')}</h2>
          <p className="text-sm text-stone-600">{device.friendly_name} {zoneHint(zone)}</p>
          <p className="text-sm text-stone-500">
            {dateLabel(date, { weekday: 'long', month: 'short', day: 'numeric' })}
            {edit.kind === 'slot' && (repeatWeekly ? ' · repeats weekly' : ' only')}
          </p>
          {edit.kind === 'slot' && edit.replace && <p className="truncate text-sm text-stone-600">Replaces {slots[edit.index].title}</p>}
        </div>
        <button type="button" className="gallery-action" aria-label="Close" disabled={pending} onClick={onClose}><X size={18}/></button>
      </div>
      {slot && <>
        <label className="block text-sm font-medium">Start time
          <input type="time" required value={slot.start} className={field}
            onChange={event => { setError(''); setSlot({ ...slot, start: event.target.value }) }} />
        </label>
        {localPlaylist && (
          <PhotoSource source={slotSource} onChange={updateLocalSource} />
        )}
        {rotatingSlot && <>
          <label className="block text-sm font-medium">Change photo every
            <select className={field} value={custom ? 'custom' : slot.minutes ?? defaultAlbumMinutes}
              onChange={event => {
                setCustom(event.target.value === 'custom')
                if (event.target.value !== 'custom') setSlot({ ...slot, minutes: Number(event.target.value) })
              }}>
              {[...new Set([15, 30, 60, 120, 180, 240, 360, 480, 720, 1440, slot.minutes ?? defaultAlbumMinutes])]
                .sort((a,b) => a-b).map(n => <option key={n} value={n}>{cadence(n)}</option>)}
              <option value="custom">Custom…</option>
            </select>
          </label>
          {custom && <label className="block text-sm font-medium">Minutes
            <input type="number" className={field} required min={5} max={1440} value={slot.minutes || ''}
              onChange={e => setSlot({ ...slot, minutes: Number(e.target.value) })}/>
          </label>}
          <fieldset>
            <legend className="mb-1.5 text-sm font-medium">Photo order</legend>
            <div className="flex gap-2">
              <button type="button" className={choice} aria-pressed={(slot.order ?? 'numeric') === 'numeric'} onClick={() => setSlot({ ...slot, order: 'numeric' })}><ListOrdered size={16}/>Numeric</button>
              <button type="button" className={choice} aria-pressed={slot.order === 'shuffle'} onClick={() => setSlot({ ...slot, order: 'shuffle' })}><Shuffle size={16}/>Shuffle</button>
            </div>
            <p className="mt-2 text-xs text-stone-500">{slot.order === 'shuffle' ? 'Show every photo once before shuffling again.' : 'Plays photos in sequence.'}</p>
          </fieldset>
        </>}
        {liveSlot && <>
          <label className="block text-sm font-medium">Refresh automatically
            <select className={field} value={custom ? 'custom' : slot.minutes ?? ''}
              onChange={event => {
                const raw = event.target.value
                setCustom(raw === 'custom')
                if (raw === '') setSlot({ ...slot, minutes: null })
                else if (raw !== 'custom') setSlot({ ...slot, minutes: Number(raw) })
                else if (!slot.minutes) setSlot({ ...slot, minutes: 60 })
              }}>
              <option value="">Once at start</option>
              {[...new Set([15, 30, 60, 120, 180, 240, 360, 480, 720, 1440, ...(slot.minutes ? [slot.minutes] : [])])]
                .sort((a, b) => a - b).map(n => <option key={n} value={n}>Every {interval(n)}</option>)}
              <option value="custom">Custom…</option>
            </select>
          </label>
          {custom && <label className="block text-sm font-medium">Minutes
            <input type="number" className={field} required min={5} max={1440} value={slot.minutes || ''}
              onChange={e => setSlot({ ...slot, minutes: Number(e.target.value) })}/>
          </label>}
        </>}
        {slot.start && <p className="text-sm text-stone-600">
          {following ? (slot.minutes && liveSlot ? 'Refreshes until ' : 'Until ') + following.start + ' · ' + following.title
            : rotatingSlot ? 'Rotates until midnight, then keeps the last photo.'
              : slot.minutes && liveSlot ? 'Refreshes until midnight, then keeps the last image.'
                : 'Stays on screen until the next change.'}
          {date + 'T' + slot.start < now.slice(0, 16) && <span className="mt-1 block text-amber-800">Past times in {zone} will be skipped.</span>}
        </p>}
        <fieldset className="space-y-2.5">
          <legend className="text-sm font-medium">Repeat</legend>
          <div className="flex gap-2">
            <button type="button" className={choice} aria-pressed={!repeatWeekly} onClick={() => setRepeatWeekly(false)}>This day</button>
            <button type="button" className={choice} aria-pressed={repeatWeekly} onClick={() => setRepeatWeekly(true)}>Weekly</button>
          </div>
          {repeatWeekly && <>
            <div className="grid grid-cols-4 gap-1 sm:grid-cols-7">{dayNames.map((day, i) =>
              <button type="button" key={day} aria-label={day} className={choice} aria-pressed={days.includes(i)}
                onClick={() => setDays(days.includes(i) ? days.filter(x => x !== i) : [...days, i])}>{day.slice(0,3)}</button>)}</div>
            <div className="flex gap-4 text-sm text-action">
              <button type="button" onClick={() => setDays([0,1,2,3,4])}>Weekdays</button>
              <button type="button" onClick={() => setDays([5,6])}>Weekends</button>
              <button type="button" onClick={() => setDays([0,1,2,3,4,5,6])}>Every day</button>
            </div>
          </>}
        </fieldset>
      </>}
      {edit.kind === 'repeat' && <>
        <div className="space-y-2">{slots.map(x => <div key={x.start} className="flex items-baseline gap-3 text-sm">
          <span className="tabular-nums text-stone-500">{x.start}</span>
          <span className="truncate">{x.title}</span>
          {x.minutes && <span className="ml-auto shrink-0 text-xs text-stone-500">Every {interval(x.minutes)}</span>}
        </div>)}</div>
        <fieldset>
          <legend className="mb-2 text-sm font-medium">{clearing ? 'Clear on' : 'Repeat on'}</legend>
          <div className="grid grid-cols-4 gap-1 sm:grid-cols-7">{dayNames.map((day, i) =>
            <button type="button" key={day} aria-label={day} className={choice} aria-pressed={days.includes(i)}
              onClick={() => setDays(days.includes(i) ? days.filter(x => x !== i) : [...days, i])}>{day.slice(0,3)}</button>)}</div>
          <div className="mt-2 flex gap-4 text-sm text-action">
            <button type="button" onClick={() => setDays([0,1,2,3,4])}>Weekdays</button>
            <button type="button" onClick={() => setDays([5,6])}>Weekends</button>
            <button type="button" onClick={() => setDays([0,1,2,3,4,5,6])}>Every day</button>
          </div>
        </fieldset>
        <p className="text-sm text-stone-600">{clearing ? 'Clears' : 'Replaces'} the usual plan on selected days from {dateLabel(date, { day:'numeric', month:'long', year:'numeric' })}. Other one-off dates stay unchanged.</p>
      </>}
      {edit.kind === 'restore' && <p className="text-sm text-stone-600">Remove this date’s changes and use its usual weekly plan.</p>}
      {onAdvanced && slot && <button type="button" className="text-sm font-medium text-action hover:underline"
        disabled={pending || !slot.start} onClick={() => onAdvanced(date + 'T' + slot.start)}>Advanced schedule</button>}
      {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
      <div className="flex flex-wrap items-center justify-end gap-3 text-sm font-medium">
        {edit.kind === 'slot' && !adding && !edit.replace && <button type="button" className="mr-auto min-h-11 text-red-700" disabled={pending} onClick={() => save(true)}>Remove</button>}
        <button type="button" className="min-h-11 px-1 text-stone-600" disabled={pending} onClick={onClose}>Cancel</button>
        <button className="min-h-11 rounded-full bg-action px-4 text-on-action hover:bg-action-hover disabled:opacity-50" disabled={pending || missingSource || ((edit.kind === 'repeat' || repeatWeekly) && !days.length)}>{action}</button>
      </div>
    </form>
  </Dialog>
}
