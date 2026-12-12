import { useEffect, useRef, useState } from 'react'
import { Images, ListOrdered, Shuffle, X } from 'lucide-react'
import { api, type DayPlan, type PlanSlot } from '../api/client'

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

export type Edit = { date: string; plan?: DayPlan } & (
  | { kind: 'slot'; slot: PlanSlot; index: number; replace?: boolean }
  | { kind: 'repeat' | 'restore' }
)

const field = 'mt-1.5 block min-h-11 w-full rounded-xl border border-stone-300 bg-surface px-3 py-2 text-base text-stone-900'
const choice = 'flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-lg border border-stone-200 px-1 text-sm font-medium hover:border-action aria-pressed:border-action aria-pressed:bg-tint aria-pressed:text-action'

export function PlanEditor({ edit, deviceId, now, zone, onClose, onSaved }: {
  edit: Edit; deviceId: number; now: string; zone: string; onClose: () => void; onSaved: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const { date, plan } = edit
  const [slot, setSlot] = useState(edit.kind === 'slot' ? edit.slot : null)
  const [days, setDays] = useState([weekday(date)])
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [custom, setCustom] = useState(false)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  const slots = plan?.slots ?? []
  const adding = edit.kind === 'slot' && edit.index < 0
  const following = edit.kind === 'slot' && slot
    ? slots.find((x, i) => i !== edit.index && x.start > slot.start) : undefined
  const clearing = edit.kind === 'repeat' && !slots.length
  const action = clearing ? 'Clear selected days' : edit.kind === 'repeat' ? 'Repeat weekly' : edit.kind === 'restore' ? 'Restore plan'
    : adding ? 'Add to day' : edit.kind === 'slot' && edit.replace ? 'Replace' : 'Save changes'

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
    setPending(true)
    try {
      await api.saveDay(deviceId, {
        date, previous: plan?.id ?? null, restore: edit.kind === 'restore',
        slots: next, weekdays: edit.kind === 'repeat' ? days : [],
      })
      onSaved()
    } catch (e) {
      setError((e as Error).message)
      setPending(false)
    }
  }

  return <dialog ref={ref} aria-labelledby="plan-editor-name"
    onCancel={event => { event.preventDefault(); if (!pending) onClose() }}
    className="fixed inset-0 m-auto max-h-[92dvh] w-[min(94vw,420px)] overflow-auto rounded-2xl bg-surface p-5 text-stone-900 shadow-xl backdrop:bg-stone-950/45">
    <form className="space-y-5" onSubmit={event => { event.preventDefault(); void save() }}>
      <div className="flex items-start gap-3">
        {slot && (slot.thumbnail ? <img alt="" src={slot.thumbnail} className="h-12 w-16 shrink-0 rounded-lg object-cover" /> : <Images />)}
        <div className="min-w-0 flex-1">
          <h2 id="plan-editor-name" className="text-lg font-semibold wrap-anywhere">{slot?.title ?? (clearing ? 'Clear weekly plan?' : edit.kind === 'repeat' ? 'Repeat this day' : 'Restore the weekly plan?')}</h2>
          <p className="text-sm text-stone-500">{dateLabel(date, { weekday: 'long', month: 'short', day: 'numeric' })}{edit.kind === 'slot' && ' only'}</p>
          {edit.kind === 'slot' && edit.replace && <p className="truncate text-sm text-stone-600">Replaces {slots[edit.index].title}</p>}
        </div>
        <button type="button" className="gallery-action" aria-label="Close" disabled={pending} onClick={onClose}><X size={18}/></button>
      </div>
      {slot && <>
        <label className="block text-sm font-medium">Start time
          <input type="time" required value={slot.start} className={field}
            onChange={event => { setError(''); setSlot({ ...slot, start: event.target.value }) }} />
        </label>
        {slot.album && <>
          <label className="block text-sm font-medium">Change photo every
            <select className={field} value={custom ? 'custom' : slot.minutes ?? 180}
              onChange={event => {
                setCustom(event.target.value === 'custom')
                if (event.target.value !== 'custom') setSlot({ ...slot, minutes: Number(event.target.value) })
              }}>
              {[...new Set([15, 30, 60, 120, 180, 240, 360, 480, 720, 1440, slot.minutes ?? 180])]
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
              <button type="button" className={choice} aria-pressed={slot.order === 'numeric'} onClick={() => setSlot({ ...slot, order: 'numeric' })}><ListOrdered size={16}/>Numeric</button>
              <button type="button" className={choice} aria-pressed={slot.order === 'shuffle'} onClick={() => setSlot({ ...slot, order: 'shuffle' })}><Shuffle size={16}/>Shuffle</button>
            </div>
            <p className="mt-2 text-xs text-stone-500">{slot.order === 'shuffle' ? 'Show every photo once before shuffling again.' : 'By original filename, so 2.jpg comes before 10.jpg.'}</p>
          </fieldset>
        </>}
        {slot.start && <p className="text-sm text-stone-600">
          {following ? 'Until ' + following.start + ' · ' + following.title
            : slot.album ? 'Rotates until midnight, then keeps the last photo.' : 'Stays on screen until the next change.'}
          {date + 'T' + slot.start < now.slice(0, 16) && <span className="mt-1 block text-amber-800">Past times in {zone} will be skipped.</span>}
        </p>}
      </>}
      {edit.kind === 'repeat' && <>
        <div className="space-y-2">{slots.map(x => <div key={x.start} className="flex items-baseline gap-3 text-sm">
          <span className="tabular-nums text-stone-500">{x.start}</span>
          <span className="truncate">{x.title}</span>
          {x.minutes && <span className="ml-auto shrink-0 text-xs text-stone-500">Every {cadence(x.minutes)}</span>}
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
      {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
      <div className="flex flex-wrap items-center justify-end gap-3 text-sm font-medium">
        {edit.kind === 'slot' && !adding && !edit.replace && <button type="button" className="mr-auto min-h-11 text-red-700" disabled={pending} onClick={() => save(true)}>Remove</button>}
        <button type="button" className="min-h-11 px-1 text-stone-600" disabled={pending} onClick={onClose}>Cancel</button>
        <button className="min-h-11 rounded-xl bg-action px-4 text-on-action hover:bg-action-hover disabled:opacity-50" disabled={pending || !days.length}>{action}</button>
      </div>
    </form>
  </dialog>
}
