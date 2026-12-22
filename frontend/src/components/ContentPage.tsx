import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { api } from '../api/client'

// Each mounted view observes just its current page. Inactive pages stay cached
// briefly and become stale on content events without being fetched again.
export function useContentPage({
  kind, search, favorite = false, album = '', perPage = 24, enabled = true, initialPage = 1,
}: {
  kind: string; search: string; favorite?: boolean; album?: string; perPage?: number; enabled?: boolean; initialPage?: number
}) {
  const [q, setQ] = useState(search.trim())
  useEffect(() => {
    const timer = setTimeout(() => setQ(search.trim()), 200)
    return () => clearTimeout(timer)
  }, [search])
  const filters = JSON.stringify([kind, q, favorite, album, perPage])
  const [cursor, setCursor] = useState({ filters, page: initialPage })
  const page = cursor.filters === filters ? cursor.page : 1
  const params = { kind, q, favorite, album, page, perPage }
  const query = useQuery({
    queryKey: ['content', 'page', params],
    queryFn: ({ signal }) => api.listContent(params, signal),
    enabled: enabled && q === search.trim(),
    gcTime: 60_000,
  })
  const total = query.data?.total
  const last = Math.max(1, Math.ceil((total ?? 0) / perPage))
  useEffect(() => {
    if (cursor.filters !== filters) setCursor({ filters, page: 1 })
    else if (total !== undefined && page > last) setCursor({ filters, page: last })
  }, [cursor.filters, filters, page, total, last])
  const pending = q !== search.trim() || query.isPending || (total !== undefined && page > last)
  return {
    items: pending ? [] : query.data?.items ?? [],
    pending,
    error: query.isError,
    retry: query.refetch,
    pager: { page, last, total: total ?? 0, perPage, go: (next: number) => setCursor({ filters, page: next }) },
  }
}

export function ContentPager({ pager, onNavigate }: {
  pager: ReturnType<typeof useContentPage>['pager']; onNavigate?: () => void
}) {
  const { page, last, total, perPage, go } = pager
  if (last < 2) return null
  function move(next: number) {
    go(next)
    onNavigate?.()
  }
  const button = 'rounded-lg border border-stone-200 bg-surface p-2 hover:bg-stone-100 disabled:opacity-40'
  return (
    <nav aria-label="Content pages" className="flex items-center justify-center gap-4 text-xs text-stone-600">
      <button type="button" className={button} aria-label="Previous page" disabled={page === 1}
        onClick={() => move(page - 1)}><ChevronLeft className="h-4 w-4" /></button>
      <span aria-live="polite">{(page - 1) * perPage + 1}–{Math.min(page * perPage, total)} of {total}</span>
      <button type="button" className={button} aria-label="Next page" disabled={page >= last}
        onClick={() => move(page + 1)}><ChevronRight className="h-4 w-4" /></button>
    </nav>
  )
}
