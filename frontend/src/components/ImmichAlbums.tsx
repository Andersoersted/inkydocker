import { useState } from 'react'
import { localTimestamp } from '../api/time'
import { useFeedback } from './Feedback'
import { useQuery } from '@tanstack/react-query'
import { ChevronLeft, Images, RefreshCw, Repeat } from 'lucide-react'
import { api, type LocalAlbum } from '../api/client'

export function useImmichAlbums(enabled = true) {
  return useQuery({
    queryKey: ['immich-subscriptions'],
    queryFn: () => api.listImmichSubscriptions().then(r => r.subscriptions.filter(a => a.enabled)),
    enabled,
    staleTime: 0,
  })
}

export function albumLabel(album: LocalAlbum, albums: LocalAlbum[]) {
  return albums.some(other => other.name === album.name && other.id !== album.id)
    ? `${album.name} · #${album.id}`
    : album.name
}

export const photoCount = (n: number) => `${n} ${n === 1 ? 'photo' : 'photos'}`

const shelfSize = 6

/** Every subscribed album as a stack of prints. Opening one shows its photos. */
export function AlbumShelf({ albums, search, onOpen }: {
  albums: LocalAlbum[]; search: string; onOpen: (album: LocalAlbum) => void
}) {
  const [all, setAll] = useState(false)
  const matching = albums.filter(a => a.name.toLowerCase().includes(search.trim().toLowerCase()))
  if (!matching.length) return null
  return (
    <section aria-label="Immich albums" className="mb-7">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-xl font-bold">Albums from Immich</h2>
        {matching.length > shelfSize && <button type="button" className="min-h-11 text-sm font-semibold text-action hover:underline"
          onClick={() => setAll(!all)}>{all ? 'Show fewer' : `All ${matching.length} albums`}</button>}
      </div>
      <div className="album-shelf">
        {(all ? matching : matching.slice(0, shelfSize)).map(album => (
          <button type="button" key={album.id} aria-label={'Open ' + albumLabel(album, albums)} onClick={() => onOpen(album)}
            className="group flex min-w-0 items-center gap-6 text-left">
            {album.cover_url
              ? <img alt="" src={album.cover_url} loading="lazy" className="print-stack aspect-5/3 w-24 shrink-0 object-cover sm:w-34" />
              : <span className="print-stack grid aspect-5/3 w-24 shrink-0 place-items-center bg-stone-100 text-stone-500 sm:w-34"><Images className="size-6" /></span>}
            <span className="min-w-0">
              <span className="line-clamp-2 text-lg leading-tight font-bold wrap-anywhere group-hover:text-action">{albumLabel(album, albums)}</span>
              <span className="block text-sm text-stone-500">
                {photoCount(album.asset_count)}
                {['error', 'warning'].includes(album.last_sync_status ?? '') && <span className="text-amber-700"> · Check sync</span>}
              </span>
            </span>
          </button>
        ))}
      </div>
    </section>
  )
}

export function AlbumHeader({ album, albums, onBack, onRotate, onSynced }: {
  album: LocalAlbum; albums: LocalAlbum[]; onBack: () => void; onRotate: () => void; onSynced: () => void
}) {
  const [syncing, setSyncing] = useState(false)
  const feedback = useFeedback()

  async function sync() {
    setSyncing(true)
    feedback.clear()
    try {
      const result = await api.syncImmichSubscription(album.id)
      if (result.errors.length) feedback.failure(result.errors[0])
      else feedback.success(`${result.subscription.name} · ${result.imported} added · ${result.removed} removed`)
    } catch (error) {
      feedback.failure(error)
    } finally {
      setSyncing(false)
      onSynced()
    }
  }

  return (
    <div className="mb-4">
      <button type="button" aria-label="Back to Library" onClick={onBack}
        className="-ml-1.5 inline-flex min-h-11 items-center gap-1 text-base font-semibold text-action hover:underline">
        <ChevronLeft className="size-5" /> Library</button>
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
        <div className="min-w-0">
          <h1 className="text-3xl leading-tight font-bold wrap-anywhere sm:text-4xl">{albumLabel(album, albums)}</h1>
          <p className="text-stone-500">{photoCount(album.asset_count)} from Immich · {album.last_synced_at
            ? `Last sync ${localTimestamp(album.last_synced_at)}` : 'Waiting for first sync'}</p>
          {album.last_sync_status !== 'success' && album.last_sync_message &&
            <p className="mt-1 text-sm break-words text-amber-800">{album.last_sync_message}</p>}
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" disabled={syncing} onClick={sync} className="wall-button">
            <RefreshCw className={'size-4.5 ' + (syncing ? 'animate-spin' : '')} /> Sync now</button>
          <button type="button" onClick={onRotate} className="wall-button"><Repeat className="size-4.5" /> Rotate whole album</button>
        </div>
      </div>
      {feedback.message && <div className="mt-3">{feedback.message}</div>}
    </div>
  )
}
