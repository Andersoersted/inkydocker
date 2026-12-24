import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

// Events are hints, never a source of truth. React Query refetches only active
// views. On reconnect (or a gateway restart), reconcile any changes we missed.
export function useDashboardEvents(enabled = true) {
  const client = useQueryClient()
  const [live, setLive] = useState(false)
  useEffect(() => {
    if (!enabled) {
      setLive(false)
      return
    }
    let source: EventSource | undefined
    let retry: number | undefined
    let opened = false
    const pending = new Map<string, number>()

    function invalidate(topic: string, id?: number) {
      const key = id ? [topic, id] : [topic]
      const name = key.join('/')
      if (pending.has(name)) return
      pending.set(name, window.setTimeout(() => {
        pending.delete(name)
        if (!document.hidden) void client.invalidateQueries({ queryKey: key })
      }, topic === 'content' ? 500 : 100))
    }

    function reconcile() {
      if (!document.hidden) void client.invalidateQueries()
    }

    function connect() {
      if (!window.EventSource) return
      source = new EventSource('/api/v1/events')
      source.onopen = () => {
        if (opened) reconcile()
        opened = true
        setLive(true)
      }
      source.onerror = () => {
        setLive(false)
        opened = true
        // The browser reconnects automatically unless the response is fatal.
        if (source?.readyState === EventSource.CLOSED) retry = window.setTimeout(connect, 30_000)
      }
      source.onmessage = event => {
        let message
        try { message = JSON.parse(event.data) } catch { return }
        const id = Number.isSafeInteger(message?.device_id) ? message.device_id : undefined
        switch (message?.topic) {
          case 'devices':
            invalidate('devices')
            invalidate('node-status', id)
            invalidate('node-history', id)
            break
          case 'immich':
            invalidate('immich-subscriptions')
            invalidate('content')
            break
          case 'schedules':
          case 'content':
          case 'ai-status':
            invalidate(message.topic)
            break
          case 'all': reconcile()
        }
      }
    }
    connect()
    document.addEventListener('visibilitychange', reconcile)
    return () => {
      source?.close()
      window.clearTimeout(retry)
      pending.forEach(timer => window.clearTimeout(timer))
      document.removeEventListener('visibilitychange', reconcile)
    }
  }, [client, enabled])

  useEffect(() => {
    if (!enabled || live) return
    const timer = setInterval(() => {
      if (!document.hidden) void client.invalidateQueries({ type: 'active' })
    }, 30_000)
    return () => clearInterval(timer)
  }, [enabled, live, client])
  return live
}
