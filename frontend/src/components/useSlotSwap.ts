import { useRef, useState, type DragEvent, type KeyboardEvent, type PointerEvent } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { api, type DayPlan } from '../api/client'

const swapType = 'application/x-inky-slot'
type Notice = { date: string; version: number; times: string[]; restore: boolean }

export function useSlotSwap(device: number | undefined, date: string, plan?: DayPlan) {
  const client = useQueryClient()
  const source = useRef<{ index: number; version: number; day: string } | null>(null)
  const [active, setActive] = useState(-1)
  const [target, setTarget] = useState(-1)
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState<Notice>()
  const [error, setError] = useState('')
  const slots = plan?.slots ?? []
  const enabled = slots.length > 1 && !saving

  function reset() {
    source.current = null
    setActive(-1)
    setTarget(-1)
  }

  async function save(times: string[], undo = false) {
    if (!device || !plan || saving) return
    setSaving(true)
    setError('')
    setNotice(undefined)
    try {
      const result = await api.saveDay(device, {
        date, previous: plan.id, ...(undo && notice?.restore ? { restore: true } : { swap: times }),
      })
      if (!undo && result.plan_id) {
        setNotice({ date, version: result.plan_id, times, restore: !!plan.weekdays.length })
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      await client.invalidateQueries({ queryKey: ['schedules'] })
      setSaving(false)
    }
  }

  function begin(index: number) {
    if (!plan || !enabled) return
    source.current = { index, version: plan.id, day: date }
    setActive(index)
    setError('')
  }

  function allowed(index: number) {
    const from = source.current
    return from && from.version === plan?.id && from.day === date &&
      index !== from.index && !!slots[index] && !!slots[from.index]
  }

  function finish(index: number) {
    const from = source.current
    if (from && allowed(index)) void save([slots[from.index].start, slots[index].start])
    reset()
  }

  function row(index: number) {
    return {
      'data-slot-index': index,
      'data-moving': index === active,
      draggable: enabled,
      title: enabled ? 'Drag onto another item to swap times, or use Alt + ↑ / ↓' : undefined,
      'aria-keyshortcuts': enabled ? 'Alt+ArrowUp Alt+ArrowDown' : undefined,
      onKeyDown: (event: KeyboardEvent) => {
        if (!event.altKey || !enabled || !['ArrowUp','ArrowDown'].includes(event.key)) return
        event.preventDefault()
        if (event.repeat) return
        const other = index + (event.key === 'ArrowUp' ? -1 : 1)
        if (slots[other]) void save([slots[index].start, slots[other].start])
      },
      onDragStart: (event: DragEvent) => {
        if (!enabled || source.current) return event.preventDefault()
        event.dataTransfer.effectAllowed = 'move'
        event.dataTransfer.setData(swapType, 'swap')
        begin(index)
      },
      onDragEnd: reset,
    }
  }

  function over(event: DragEvent, index: number) {
    if (!source.current) return false
    if (allowed(index) && event.dataTransfer.types.includes(swapType)) {
      event.preventDefault()
      event.dataTransfer.dropEffect = 'move'
      setTarget(index)
    } else setTarget(-1)
    return true
  }

  // Touch dragging starts on the grip only, leaving the rest of the list scrollable.
  function hit(event: PointerEvent) {
    const node = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>('[data-slot-index]')
    return node && node.closest('.planner') === event.currentTarget.closest('.planner')
      ? Number(node.dataset.slotIndex) : -1
  }
  function grip(index: number) {
    return {
      onPointerDown: (event: PointerEvent) => {
        if (event.pointerType === 'mouse' || !event.isPrimary || !enabled) return
        event.preventDefault()
        event.currentTarget.setPointerCapture(event.pointerId)
        begin(index)
      },
      onPointerMove: (event: PointerEvent) => {
        if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
        const other = hit(event)
        setTarget(allowed(other) ? other : -1)
      },
      onPointerUp: (event: PointerEvent) => {
        if (event.currentTarget.hasPointerCapture(event.pointerId)) finish(hit(event))
      },
      onLostPointerCapture: reset,
      onClick: (event: React.MouseEvent) => event.stopPropagation(),
    }
  }

  const last = notice?.date === date && notice.version === plan?.id ? notice : undefined
  return {
    active, target, row, grip, over, leave: () => setTarget(-1), finish, saving, error, last,
    undo: () => last && save(last.times, true),
    dismiss: () => { setError(''); setNotice(undefined) },
  }
}
