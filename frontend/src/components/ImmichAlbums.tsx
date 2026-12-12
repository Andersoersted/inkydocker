import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { CalendarPlus, Images, LayoutGrid, RefreshCw } from 'lucide-react'
import { api, type ContentItem, type LocalAlbum } from '../api/client'

export function useImmichAlbums(enabled = true) {
  return useQuery({
    queryKey: ['immich-subscriptions'],
    queryFn: () => api.listImmichSubscriptions().then(r => r.subscriptions.filter(a => a.enabled)),
    enabled,
    staleTime: 0,
    refetchInterval: 60_000,
  })
}

export function albumLabel(album: LocalAlbum, albums: LocalAlbum[]) {
  return albums.some(other => other.name === album.name && other.id !== album.id)
    ? `${album.name} · #${album.id}`
    : album.name
}

export function ImmichAlbums({ albums, selected, items, onSelect, onRotate, onRefresh }: {
  albums: LocalAlbum[]
  selected?: LocalAlbum
  items: ContentItem[]
  onSelect: (id: string) => void
  onRotate: (album: LocalAlbum) => void
  onRefresh: () => void
}) {
  const [syncing, setSyncing] = useState<number>()
  const [notice, setNotice] = useState('')
  const covers = new Map(items.map(item => [item.id, item.thumbnail_url]))
  const strip = useRef<HTMLDivElement>(null)
  useEffect(() => {
    function revealSelection() {
      const row = strip.current
      const active = row?.querySelector<HTMLButtonElement>('[aria-pressed="true"]')
      if (row && active) {
        const left = active.offsetLeft
        if (left < row.scrollLeft || left + active.offsetWidth > row.scrollLeft + row.clientWidth) {
          row.scrollLeft = left - (row.clientWidth - active.offsetWidth) / 2
        }
      }
    }
    revealSelection()
    window.addEventListener('resize', revealSelection)
    return () => window.removeEventListener('resize', revealSelection)
  }, [selected?.id, selected?.name])

  async function sync(album: LocalAlbum) {
    setSyncing(album.id)
    setNotice('')
    try {
      const result = await api.syncImmichSubscription(album.id)
      setNotice(result.errors[0] || `${result.subscription.name} · ${result.imported} added · ${result.removed} removed`)
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setSyncing(undefined)
      onRefresh()
    }
  }

  return (
    <section aria-label="Immich albums" className="mb-5">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-stone-800">Immich albums</h2>
        <select aria-label="Filter by Immich album" value={selected?.immich_album_id ?? ''}
          onChange={event => { setNotice(''); onSelect(event.target.value) }}
          className="max-w-[52%] rounded-lg border border-stone-200 bg-white px-2 py-1 text-xs text-stone-700">
          <option value="">All albums</option>
          {albums.map(album => (
            <option key={album.id} value={album.immich_album_id}>{albumLabel(album, albums)}</option>
          ))}
        </select>
      </div>
      <div ref={strip} className="relative flex gap-2 overflow-x-auto pb-2">
        <button type="button" aria-pressed={!selected} onClick={() => { setNotice(''); onSelect('') }}
          className="flex shrink-0 flex-col items-center justify-center gap-1 rounded-xl border border-stone-200 bg-white px-4 text-xs font-medium text-stone-600 aria-pressed:border-stone-900 aria-pressed:bg-stone-900 aria-pressed:text-white">
          <LayoutGrid className="h-4 w-4" /> All items
        </button>
        {albums.map(album => {
          const cover = covers.get(album.content_ids[0])
          const issue = ['error', 'warning'].includes(album.last_sync_status ?? '')
          return (
            <button type="button" key={album.id} aria-pressed={album.id === selected?.id} title={albumLabel(album, albums)}
              onClick={() => { setNotice(''); onSelect(album.immich_album_id) }}
              className="flex w-60 shrink-0 items-center gap-3 rounded-xl border border-stone-200 bg-white p-2 text-left transition hover:border-stone-400 aria-pressed:border-emerald-600 aria-pressed:bg-emerald-50">
              {cover
                ? <img alt="" src={cover} className="h-12 w-14 shrink-0 rounded-lg object-cover" />
                : <span className="grid h-12 w-14 shrink-0 place-items-center rounded-lg bg-stone-100 text-stone-400"><Images className="h-5 w-5" /></span>}
              <span className="min-w-0">
                <span className="flex gap-1 text-sm font-medium text-stone-900">
                  <span className="truncate">{album.name}</span>
                  {albumLabel(album, albums) !== album.name && <span className="shrink-0">· #{album.id}</span>}
                </span>
                <span className="block text-xs text-stone-500">
                  {album.asset_count} {album.asset_count === 1 ? 'photo' : 'photos'}
                  {issue && <span className="text-amber-700"> · Check sync</span>}
                </span>
              </span>
            </button>
          )
        })}
      </div>
      {selected && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-stone-200 bg-white p-3">
          <div className="min-w-0 flex-1 basis-44">
            <h3 className="break-words text-base font-semibold text-stone-900">{albumLabel(selected, albums)}</h3>
            <p className="text-xs text-stone-500">{selected.last_synced_at
              ? `Last sync ${new Date(selected.last_synced_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}`
              : 'Waiting for first sync'}</p>
            {selected.last_sync_status !== 'success' && selected.last_sync_message &&
              <p className="mt-1 break-words text-xs text-amber-800">{selected.last_sync_message}</p>}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
            <button type="button" disabled={!!syncing} onClick={() => sync(selected)}
              className="flex items-center gap-1.5 rounded-lg border border-stone-200 px-3 py-2 hover:bg-stone-50 disabled:opacity-50">
              <RefreshCw className={`h-3.5 w-3.5 ${syncing === selected.id ? 'animate-spin' : ''}`} /> Sync now
            </button>
            <button type="button" onClick={() => onRotate(selected)}
              className="flex items-center gap-1.5 rounded-lg bg-stone-900 px-3 py-2 text-white hover:bg-stone-800">
              <CalendarPlus className="h-3.5 w-3.5" /> Rotate album
            </button>
          </div>
        </div>
      )}
      {notice && <p role="status" className="mt-2 text-xs text-stone-700">{notice}</p>}
    </section>
  )
}
