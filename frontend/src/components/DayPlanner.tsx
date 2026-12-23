import { useEffect, useRef, useState, type DragEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight, GripVertical, Images, Repeat, Send } from 'lucide-react'
import { useSlotSwap } from './useSlotSwap'
import { api, type DayPlan, type Device, type PlanSlot, type ScheduleRule } from '../api/client'
import { albumLabel, useImmichAlbums } from './ImmichAlbums'
import type { ScheduleTarget } from '../App'
import { Notice, useFeedback } from './Feedback'
import { zoneHint } from '../api/time'
import { albumChoice, itemChoice, pickedChoice, PlannerLibrary, plannerDragType } from './PlannerLibrary'
import { useConfirmation } from './Dialog'
import { DisplayedTitle, wallColor } from './DisplayWall'
import { DisplayFrame } from './DisplayFrame'
import { dateLabel, dayNames, interval, PlanEditor, weekday, type Edit } from './PlanEditor'

type View = 'Day' | 'Week' | 'Month'
type Choice = Omit<PlanSlot, 'start'>
const iso = (date: Date) => date.toISOString().slice(0, 10)
const shift = (date: string, days: number) => iso(new Date(Date.parse(date) + days * 86_400_000))
const rotates = (slot: PlanSlot) => !!slot.album || !!slot.playlist_all || Array.isArray(slot.photo_ids)
function describe(slot: PlanSlot) {
  if (rotates(slot)) {
    const what = slot.album ? 'Whole album' : slot.photo_ids ? 'Picked photos' : 'Library photos'
    return `${what} · every ${interval(slot.minutes ?? 180)}${slot.order === 'shuffle' ? ' · shuffled' : ''}`
  }
  if (slot.minutes) return `Refreshes every ${interval(slot.minutes)}`
  if (slot.from_album) return `One photo from ${slot.from_album}`
  return slot.kind === 'photo' ? 'Photo' : 'Refreshes once at the start'
}
const dateDay = (date: string) => String(Number(date.slice(-2)))
const short = (date: string) => dateLabel(date, { day: 'numeric', month: 'short' })

function nextMonth(date: string, direction: number) {
  const d = new Date(date)
  const target = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + direction, d.getUTCDate())
  const last = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + direction + 1, 0)
  return iso(new Date(Math.min(target, last)))
}

function defaultStart(day: string, now: string, slots: PlanSlot[]) {
  const first = day === now.slice(0, 10) ? Number(now.slice(11, 13)) + 1 : 9
  for (let n = 0; n < 24; n++) {
    const clock = String((first + n) % 24).padStart(2, '0') + ':00'
    if (!slots.some(x => x.start === clock)) return clock
  }
  return '09:30'
}

function repeatLabel(weekdays: number[]) {
  if (weekdays.length === 7) return 'Repeats every day'
  const sorted = [...weekdays].sort((a, b) => a - b)
  if (sorted.join(',') === '0,1,2,3,4') return 'Repeats weekdays'
  if (sorted.join(',') === '5,6') return 'Repeats weekends'
  return 'Repeats ' + sorted.map(d => dayNames[d].slice(0, 3)).join(', ')
}

function advancedTime(rule: ScheduleRule, date: string) {
  if (!rule.enabled) return null
  const block = rule.time_block
  if (block) return date >= block.first_date && block.days.includes(weekday(date)) ? block.start : null
  const next = rule.next_run_at.slice(0, 10)
  if (date < next) return null
  if (date === next || rule.rule_type === 'daily' || (rule.rule_type === 'weekly' && weekday(next) === weekday(date))) {
    return rule.next_run_at.slice(11, 16)
  }
  if (rule.rule_type === 'monthly') {
    const startDay = Number(next.slice(8, 10))
    const year = Number(date.slice(0, 4))
    const month = Number(date.slice(5, 7))
    const lastDay = new Date(Date.UTC(year, month, 0)).getUTCDate()
    if (Number(date.slice(8, 10)) === Math.min(startDay, lastDay)) {
      return rule.next_run_at.slice(11, 16)
    }
  }
  return rule.first_runs?.find(run => run.startsWith(date))?.slice(11, 16) ?? null
}

interface Props {
  devices: Device[]
  displayId?: number
  onSelectDisplay: (id: number) => void
  initialTarget?: ScheduleTarget
  onOpenNew: (target: ScheduleTarget) => void
  onTargetHandled: () => void
  onOpenAdd: () => void
  onChanged: () => void
  onAdvanced: () => void
  schedules: ScheduleRule[]
}

export function DayPlanner({ devices, displayId, onSelectDisplay, initialTarget, onTargetHandled, onOpenNew, onOpenAdd, onChanged, onAdvanced, schedules }: Props) {
  const feedback = useFeedback()
  const [shortcut, setShortcut] = useState<ScheduleTarget>()
  const [cursor, setCursor] = useState('')
  const [view, setView] = useState<View>('Day')
  const [edit, setEdit] = useState<Edit>()
  const [chosen, setChosen] = useState<{ date: string; start: string }>()
  const [working, setWorking] = useState(false)
  const { ask, dialog } = useConfirmation()
  const [hot, setHot] = useState('')
  const drag = useRef<Choice | null>(null)
  const lookup = useImmichAlbums()
  const albums = lookup.data ?? []
  const device = devices.find(d => d.id === displayId)
  const month = cursor.slice(0, 7)
  const calendar = useQuery({
    queryKey: ['schedules', 'plan', device?.id, month],
    queryFn: () => api.calendar(device!.id, cursor),
    enabled: !!device,
    staleTime: 0,
  })
  const data = calendar.data
  const today = data?.now.slice(0, 10) ?? ''
  const date = cursor || today

  function getPlan(day: string): DayPlan | undefined {
    const id = data?.days[day]
    return id ? data?.plans[id] : undefined
  }

  useEffect(() => {
    // A cached plan may predate the last edit, and saving against it would be refused.
    if (!initialTarget || !data || !device || calendar.isFetching) return
    const { album, item, photos } = initialTarget
    if (!album && !item && !photos) return
    setShortcut(photos ? undefined : initialTarget)
    const id = data.days[date]
    const plan = id ? data.plans[id] : undefined
    setEdit({ kind: 'slot', plan, date, index: -1, slot: {
      ...(album ? albumChoice(album, lookup.data ?? []) : photos ? pickedChoice(photos) : itemChoice(item!)), start: defaultStart(date, data.now, plan?.slots ?? []),
    } })
    onTargetHandled()
  }, [initialTarget, data, calendar.isFetching, date, device, lookup.data, onTargetHandled])

  const plan = getPlan(date)
  const swap = useSlotSwap(device?.id, date, plan)
  if (!device) return null
  if (!data) return <div className="planner-split" style={wallColor(devices, device.id)}>
    <div className="planner-wall"><div><DisplayFrame device={device} /></div></div>
    <div className="page sm:pt-(--header)!">{calendar.isError
      ? <Notice error retry={() => calendar.refetch()}>Could not load the plan.</Notice>
      : <p role="status" className="text-stone-600">Loading schedule…</p>}</div>
  </div>

  const now = data.now
  function closeEditor() { setShortcut(undefined); setEdit(undefined) }
  const slots = plan?.slots ?? []
  const rules = schedules.filter(r => r.device_id === device.id)
  const legacy = (day: string) => rules.flatMap(rule => {
    const start = advancedTime(rule, day)
    return start ? [{ start, rule }] : []
  })
  const days = Object.keys(data.days).sort()
  const week = dayNames.map((_, n) => shift(date, n - weekday(date)))
  const exception = (day: string) => getPlan(day)?.weekdays.length === 0
  const heading = view === 'Day' ? dateLabel(date, { weekday: 'long', month: 'long', day: 'numeric' })
    : view === 'Week' ? short(week[0]) + ' – ' + short(week[6]) + ' ' + week[6].slice(0,4)
      : dateLabel(date, { month: 'long', year: 'numeric' })

  function move(n: number) {
    setCursor(view === 'Month' ? nextMonth(date, n) : shift(date, view === 'Week' ? n * 7 : n))
  }
  function openDay(day: string) {
    setCursor(day)
    setView('Day')
  }
  function resolve(slot: PlanSlot) {
    const album = albums.find(a => a.immich_album_id === slot.album)
    return album ? { ...slot, title: albumLabel(album, albums), thumbnail: album.cover_url ?? null } : slot
  }
  function pick(source: Choice, day = date, index = -1) {
    const target = getPlan(day)
    const start = target?.slots[index]?.start ?? defaultStart(day, now, target?.slots ?? [])
    setEdit({ kind: 'slot', date: day, plan: target, slot: { ...source, start }, index, replace: index >= 0 })
  }
  function drop(day: string, index = -1) {
    const key = day + ':' + index
    return {
      'data-planner-drop': key,
      'data-highlight': hot === key || (index >= 0 && swap.target === index),
      onDragOver: (e: DragEvent) => {
        if (swap.over(e, index)) return
        if (!drag.current || !e.dataTransfer.types.includes(plannerDragType)) return
        e.preventDefault()
        e.dataTransfer.dropEffect = 'copy'
        setHot(key)
      },
      onDragLeave: (e: DragEvent) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setHot('')
          if (swap.target === index) swap.leave()
        }
      },
      onDrop: (e: DragEvent) => {
        if (!drag.current) {
          if (swap.active >= 0) {
            e.preventDefault()
            swap.finish(index)
          }
          return
        }
        e.preventDefault()
        pick(drag.current, day, index)
        drag.current = null
        setHot('')
      },
    }
  }

  const rows = [
    ...slots.map((entry, index) => ({ start: entry.start, slot: resolve(entry), index })),
    ...legacy(date),
  ].sort((a,b) => a.start.localeCompare(b.start))
  const monthDays = days.slice(0, days[35].slice(0, 7) === date.slice(0,7) ? 42 : 35)
  const oneOffs = days.filter(d => d.startsWith(date.slice(0,7)) && exception(d))

  // The frame shows the chosen row, or whatever the plan has on screen by now.
  const running = date === today ? slots.filter(x => x.start <= now.slice(11, 16)).length - 1 : -1
  const picked = chosen?.date === date ? slots.findIndex(x => x.start === chosen.start) : -1
  const focus = picked >= 0 ? picked : Math.max(0, running)
  const shown = slots[focus] && resolve(slots[focus])
  const editShown = () => setEdit({ kind: 'slot', date, plan, slot: shown, index: focus })

  async function run(action: () => Promise<unknown>, done: string) {
    setWorking(true)
    try {
      await action()
      feedback.success(done)
    } catch (error) {
      feedback.failure(error)
    } finally {
      setWorking(false)
      onChanged()
    }
  }
  function removeShown() {
    const { start, title } = shown
    ask({
      question: `Remove “${title}” at ${start}?`,
      detail: plan?.weekdays.length ? `Only on ${short(date)}. Other days keep it.` : undefined,
      action: 'Remove', destructive: true,
      proceed: () => run(() => api.saveDay(device!.id, {
        date, previous: plan!.id, slots: slots.filter(x => x.start !== start), weekdays: [],
      }), `Removed ${title} from ${short(date)}`),
    })
  }

  return <section aria-label="Schedule planner" aria-busy={swap.saving} inert={swap.saving}
    className="planner planner-split" style={wallColor(devices, device.id)}>
    <div className="planner-wall">
      <div role="region" aria-label="Selected in the plan" className="flex items-center gap-4 min-[60rem]:flex-col min-[60rem]:items-stretch min-[60rem]:gap-9">
        <div className="w-[42%] max-w-64 shrink-0 min-[60rem]:w-full min-[60rem]:max-w-none">
          <DisplayFrame device={device} preview={!shown ? undefined : shown.kind === 'photo' && shown.content_id
            ? { url: api.previewUrl(shown.content_id, device, 0), title: shown.title }
            : shown.thumbnail ? { url: shown.thumbnail, title: shown.title, cover: true } : undefined} />
        </div>
        <div className="min-w-0 flex-1">
          {shown ? <>
            <p className="text-4xl leading-none font-bold tracking-[-.045em] tabular-nums min-[60rem]:text-7xl">{shown.start}</p>
            <h2 className="mt-1 text-xl leading-tight font-bold wrap-anywhere min-[60rem]:text-3xl">{shown.title}</h2>
            <p className="max-[60rem]:text-sm">{describe(shown)}{focus === running && ' · Now'}</p>
            <div className="mt-3 flex flex-wrap gap-2 max-[60rem]:hidden">
              <button type="button" className="wall-button primary" onClick={editShown}>Edit</button>
              {shown.content_id && <button type="button" className="wall-button" disabled={working} title={'Send to ' + device.friendly_name}
                onClick={() => run(() => api.sendContent(shown.content_id!, device.id), `Sent ${shown.title} to ${device.friendly_name}`)}>
                <Send className="size-4.5" /> Send now</button>}
              <button type="button" className="wall-button" disabled={working} onClick={removeShown}>Remove</button>
            </div>
          </> : <>
            <h2 className="text-2xl leading-tight font-bold min-[60rem]:text-3xl">Nothing planned</h2>
            <p className="wrap-anywhere">On the wall now: <DisplayedTitle device={device} /></p>
          </>}
        </div>
      </div>
    </div>
    <div className="min-w-0 space-y-4 px-3.5 pt-6 sm:px-8 min-[60rem]:px-10 min-[60rem]:pt-[calc(var(--header)+1.5rem)]">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <h1 className="text-4xl leading-tight font-bold">Schedule</h1>
            {devices.length === 1 ? <span className="truncate text-lg font-semibold text-stone-600">{device.friendly_name}</span>
              : <select aria-label="Target display" value={device.id} className="min-h-11 max-w-52 min-w-0 truncate rounded-full bg-surface px-3.5 font-semibold"
                  onChange={e => onSelectDisplay(Number(e.target.value))}>
                  {devices.map(d => <option value={d.id} key={d.id}>{d.friendly_name}</option>)}
                </select>}
          </div>
          <div role="group" aria-label="Calendar view" className="underline-tabs -mx-3 flex">
            {(['Day', 'Week', 'Month'] as const).map(v =>
              <button type="button" key={v} aria-pressed={view === v} onClick={() => setView(v)}>{v}</button>)}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-x-1 gap-y-2">
          <button type="button" className="gallery-action -ml-2" aria-label={'Previous ' + view.toLowerCase()} onClick={() => move(-1)}><ChevronLeft size={20}/></button>
          <button type="button" className="gallery-action" aria-label={'Next ' + view.toLowerCase()} onClick={() => move(1)}><ChevronRight size={20}/></button>
          <h2 aria-live="polite" className="mr-auto text-lg font-bold sm:ml-1">{heading}</h2>
          {zoneHint(data.timezone) && <span className="text-sm text-stone-500">{data.timezone}</span>}
          {date !== today && <button type="button" onClick={() => setCursor('')} className="min-h-10 px-2 font-semibold text-action">Today</button>}
        </div>
        {view === 'Day' && <>
          <div className="grid grid-cols-7 gap-1" role="group" aria-label="Choose day">
            {week.map((d,i) => <button key={d} type="button" {...drop(d)} onClick={() => openDay(d)}
              aria-label={dateLabel(d, { weekday:'long', month:'long', day:'numeric' })} aria-pressed={date === d}
              className="relative flex flex-col items-center rounded-2xl pt-1.5 pb-2.5 text-sm font-medium hover:bg-stone-100 aria-pressed:bg-action aria-pressed:text-on-action">
              {dayNames[i].slice(0,3)}<span className="text-2xl leading-tight font-bold">{dateDay(d)}</span>
              {exception(d) && d !== date && <span className="absolute bottom-1 size-1 rounded-full bg-amber-700"/>}
            </button>)}
          </div>
          <div className="space-y-0.5">
            {rows.map(row => 'rule' in row
              ? <button type="button" key={'old'+row.rule.id} className="plan-row" onClick={onAdvanced}>
                  <time>{row.start}</time><span className="truncate font-medium">{row.rule.name}</span>
                  <span className="ml-auto text-sm text-stone-500">Advanced</span><ChevronRight size={16}/>
                </button>
              : <button type="button" key={row.index} {...drop(date,row.index)} {...swap.row(row.index)} className="plan-row"
                  aria-pressed={row.index === focus}
                  onClick={() => {
                    setChosen({ date, start: row.start })
                    // On a small screen the frame is out of sight, so go straight to the editor.
                    if (row.index === focus || window.innerWidth < 960) setEdit({ kind:'slot', date, plan, slot:row.slot, index:row.index })
                  }}>
                  <time>{row.start}</time>
                  {row.slot.thumbnail
                    ? <img alt="" draggable={false} src={row.slot.thumbnail} className={'aspect-5/3 w-14 shrink-0 object-cover sm:w-20 ' + (rotates(row.slot) ? 'print-stack small' : '')} />
                    : <span className="print-stack small grid aspect-5/3 w-14 shrink-0 place-items-center bg-stone-100 sm:w-20"><Images size={20} /></span>}
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-lg leading-tight font-bold">{row.slot.title}</span>
                    <span className="block truncate text-sm text-stone-500">{describe(row.slot)}</span>
                    {row.slot.error && <span className="block text-xs text-amber-700">{row.slot.error}</span>}
                  </span>
                  {slots.length > 1
                    ? <span {...swap.grip(row.index)} className="-mr-2 flex h-11 w-9 shrink-0 touch-none items-center justify-center text-stone-400">
                        <GripVertical size={18} />
                      </span>
                    : <ChevronRight className="shrink-0 text-stone-400" size={17} />}
                </button>)}
          </div>
          {swap.error && <p role="alert" className="text-sm text-red-700">{swap.error}
            <button type="button" onClick={swap.dismiss} className="ml-3 text-action">Dismiss</button>
          </p>}
          <div {...drop(date)} className={'rounded-2xl border-2 border-dashed border-stone-300 text-center text-sm text-stone-500 ' +
            (rows.length ? 'p-3 max-lg:hidden' : 'px-4 py-8')}>
            {swap.active >= 0 ? 'Drop on another item to swap places' : rows.length ? 'Drop here to add to the day' : 'Nothing planned. Choose something below.'}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
            {swap.last ? <span role="status" className="text-stone-500">Swapped {swap.last.times.join(' ↔ ')} · <button type="button" onClick={swap.undo} className="font-medium text-action">Undo</button>
              <button type="button" onClick={swap.dismiss} aria-label="Dismiss" className="ml-2 p-1">×</button></span>
              : exception(date) ? <span className="text-stone-500">{short(date)} only · <button type="button" className="text-action" onClick={() => setEdit({kind:'restore',date,plan})}>Restore usual plan</button></span>
              : plan?.weekdays.length ? <span className="text-stone-500">{repeatLabel(plan.weekdays)} · Edits apply to {short(date)} only.</span>
              : <span className="text-stone-500">Edits apply to {short(date)} only.</span>}
            {(!!slots.length || exception(date)) && <button type="button" onClick={() => setEdit({kind:'repeat',date,plan})}
              className="wall-button"><Repeat size={18}/>{slots.length ? 'Repeat weekly' : 'Clear weekdays…'}</button>}
          </div>
        </>}
        {view === 'Week' && <div className="divide-y divide-stone-100">
          {week.map((d,i) => {
            const list = [...(getPlan(d)?.slots.map(resolve) ?? []), ...legacy(d).map(({start,rule}) => ({start,title:rule.name}))]
              .sort((a,b) => a.start.localeCompare(b.start))
            return <button type="button" key={d} {...drop(d)} onClick={() => openDay(d)}
              className="grid w-full grid-cols-[7rem_1fr_auto] items-center gap-2 rounded-lg py-3 text-left text-sm hover:bg-stone-50 lg:grid-cols-[9rem_1fr_auto]">
              <span className={d === date ? 'font-semibold text-action' : 'font-medium'}>
                {dayNames[i]}<span className="block text-xs font-normal text-stone-500">{short(d)} {exception(d) && '· One-off'}</span>
              </span>
              <span className="flex min-w-0 flex-wrap gap-x-5 gap-y-1">
                {list.map((x,j) => <span key={j} className="min-w-0 truncate"><time className="mr-1 text-xs tabular-nums text-stone-500">{x.start}</time>{x.title}</span>)}
                {!list.length && <span className="text-xs text-stone-500">No changes</span>}
              </span>
              <ChevronRight size={15} className="text-stone-400" />
            </button>
          })}
        </div>}
        {view === 'Month' && <>
          <div className="grid grid-cols-7 gap-1 text-center text-sm">
            {dayNames.map(d => <span key={d} className="py-1 text-xs font-medium text-stone-500">{d.slice(0,3)}</span>)}
            {monthDays.map(d => <button type="button" key={d} {...drop(d)} onClick={() => openDay(d)}
              aria-label={dateLabel(d, { weekday:'long', month:'long', day:'numeric' }) + (exception(d) ? ', one-off' : '')}
              aria-pressed={date===d} className={`relative min-h-12 rounded-lg hover:bg-tint aria-pressed:ring-1 aria-pressed:ring-action sm:min-h-16 ${exception(d) ? 'bg-amber-50 font-medium text-amber-800' : d.startsWith(date.slice(0,7)) ? 'bg-stone-50' : 'text-stone-400'}`}>
              {dateDay(d)}{exception(d) && <span className="absolute bottom-1.5 left-1/2 size-1.5 -translate-x-1/2 rounded-full bg-amber-700"/>}
            </button>)}
          </div>
          {!!oneOffs.length && <div>
            <h3 className="mb-1 text-sm font-semibold">One-off dates</h3>
            {oneOffs.map(d => <button type="button" key={d} onClick={() => openDay(d)} className="flex w-full items-center gap-3 rounded-lg py-2 text-left text-sm hover:bg-stone-50">
              <span className="shrink-0 text-stone-500">{short(d)}</span>
              <span className="flex-1 truncate">{getPlan(d)?.slots.map(x=>resolve(x).title).join(' · ') || 'No changes'}</span>
              <ChevronRight size={16}/>
            </button>)}
          </div>}
        </>}
        {lookup.isError && <Notice error retry={() => lookup.refetch()}>Could not load albums.</Notice>}
        <PlannerLibrary albums={albums} onAdd={onOpenAdd} onPick={source => pick(source)}
          onDrag={source => { drag.current = source; setHot('') }} />
    </div>
    {dialog}
    {feedback.toast}
    {edit && <PlanEditor edit={edit} device={device} now={now} zone={data.timezone} onClose={closeEditor}
      onAdvanced={shortcut ? start => {
        closeEditor()
        onOpenNew({ ...shortcut, start })
      } : undefined}
      onSaved={(repeated, start) => {
        closeEditor()
        setCursor(edit.date)
        if (start) setChosen({ date: edit.date, start })
        if (edit.kind === 'repeat') setView('Week')
        feedback.success((repeated || edit.kind === 'repeat' ? 'Weekly plan updated for ' : 'Day plan updated for ') + device.friendly_name)
        onChanged()
      }}/>}
  </section>
}
