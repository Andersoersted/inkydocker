import type { ScheduleRule } from '../api/client'

const weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
const inputClass = 'mt-1 w-full min-w-0 rounded-xl border border-stone-300 bg-white px-2.5 py-2 text-sm text-stone-900 outline-none focus:border-stone-900'

export interface Timing {
  first: string
  minutes: number
  limited: boolean
  end: string
  days: number[]
}

export function initialTiming(first: string, rule?: ScheduleRule): Timing {
  const block = rule?.time_block
  return {
    first: block ? block.first_date + 'T' + block.start : first,
    minutes: rule?.interval_minutes ?? 120,
    limited: !!block,
    end: block?.end ?? (first.endsWith('20:00') ? '22:00' : '20:00'),
    days: block?.days ?? weekdays.map((_, day) => day),
  }
}

export function timingPayload(value: Timing) {
  return {
    next_run_at: value.first,
    interval_minutes: value.minutes,
    time_block: value.limited
      ? { start: value.first.slice(11), end: value.end, days: value.days }
      : null,
  }
}

export function blockSummary(rule: ScheduleRule) {
  const block = rule.time_block
  if (!block) return ''
  const days = block.days.length === 7 ? 'Daily' : block.days.map(d => weekdays[d]).join(', ')
  return `${days} · ${block.start}–${block.end}${block.end < block.start ? ' next day' : ''}`
}

export function BlockTiming({ value, onChange, repeat, fixed = false }: {
  value: Timing
  onChange: (v: Timing) => void
  repeat: boolean
  fixed?: boolean
}) {
  const update = (patch: Partial<Timing>) => onChange({ ...value, ...patch })
  const start = value.first.split('T')[1] ?? ''
  const overnight = start > value.end
  return (
    <fieldset className="space-y-3 text-xs font-medium text-stone-600">
      <legend className="sr-only">Timing</legend>
      {!fixed && (
      <div className="grid grid-cols-2 gap-1 rounded-xl bg-stone-100 p-1">
        {['Standalone', 'Time block'].map((label, index) => {
          const selected = value.limited === Boolean(index)
          return (
            <button type="button" key={label} aria-pressed={selected}
              onClick={() => update({ limited: Boolean(index) })}
              className={`rounded-lg py-2 ${selected ? 'bg-white text-stone-900 shadow-sm' : 'hover:text-stone-900'}`}>
              {label}
            </button>
          )
        })}
      </div>
      )}
      <div className={repeat ? "grid grid-cols-1 gap-3 sm:grid-cols-2" : ""}>
        <label className="min-w-0">
          {value.limited ? 'First date' : 'Start date and time'}
          <input type={value.limited ? 'date' : 'datetime-local'} required className={inputClass}
            value={value.limited ? value.first.split('T')[0] : value.first}
            onChange={e => update({ first: value.limited ? e.target.value + 'T' + start : e.target.value })} />
        </label>
        {repeat && <label className="min-w-0">Repeat every (minutes)
          <input type="number" min={5} max={10080} required className={inputClass}
            value={value.minutes || ''} onChange={e => update({ minutes: Number(e.target.value) })} />
        </label>}
      </div>
      {value.limited && (
        <>
          <div className="grid grid-cols-2 gap-3">
            <label className="min-w-0">From
              <input type="time" required className={inputClass} value={start}
                onChange={e => update({ first: value.first.split('T')[0] + 'T' + e.target.value })} />
            </label>
            <label className="min-w-0">Until{overnight ? ' (next day)' : ''}
              <input type="time" required className={inputClass} value={value.end}
                onChange={e => update({ end: e.target.value })} />
            </label>
          </div>
          <div role="group" aria-label="Block start days" className="grid grid-cols-7 gap-1">
            {weekdays.map((day, index) => {
              const selected = value.days.includes(index)
              return (
                <button type="button" key={day} aria-pressed={selected}
                  onClick={() => update({ days: selected ? value.days.filter(d => d !== index) : [...value.days, index] })}
                  className={`rounded-lg border py-2 ${selected ? 'border-stone-900 bg-stone-900 text-white' : 'border-stone-200 hover:bg-stone-50'}`}>
                  {day}
                </button>
              )
            })}
          </div>
          <p className="font-normal leading-5 text-stone-500">
            The display keeps the last image between blocks.
          </p>
        </>
      )}
    </fieldset>
  )
}
