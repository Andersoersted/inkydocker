import { Notice } from './Feedback'
import { useState } from 'react'
import { ChevronLeft, ChevronRight, Plus, Repeat, Search } from 'lucide-react'
import type { ContentItem, LocalAlbum, PlanSlot } from '../api/client'
import { useContentPage } from './ContentPage'
import { albumLabel } from './ImmichAlbums'

export const defaultAlbumMinutes = 180

type Choice = Omit<PlanSlot, 'start'>
export const plannerDragType = 'application/x-inky-library'

export function albumChoice(album: LocalAlbum, albums: LocalAlbum[]): Choice {
  return {
    album: album.immich_album_id, title: albumLabel(album, albums), thumbnail: album.cover_url ?? null,
    minutes: defaultAlbumMinutes, order: 'numeric', content_id: null,
  }
}

export function itemChoice(item: ContentItem): Choice {
  return {
    album: null, title: item.title, thumbnail: item.thumbnail_url,
    content_id: item.id, kind: item.kind, minutes: null, order: null,
  }
}

/** Several hand-picked photos that take turns, in the order they were picked. */
export function pickedChoice(photos: ContentItem[]): Choice {
  return {
    ...localRotationChoice(), playlist_all: false, photo_ids: photos.map(p => p.id),
    title: `Rotation · ${photos.length} photos`, thumbnail: photos[0].thumbnail_url,
  }
}

export function localRotationChoice(): Choice {
  return {
    album: null,
    content_id: null,
    photo_ids: null,
    playlist_all: true,
    playlist_tag: null,
    playlist_favorites_only: false,
    title: 'Rotate library photos',
    thumbnail: null,
    minutes: defaultAlbumMinutes,
    order: 'numeric',
  }
}

/** Everything that can go on the day: any single photo, a whole album, or a widget. */
export function PlannerLibrary({ albums, onAdd, onPick, onDrag }: {
  albums: LocalAlbum[]
  onAdd: () => void
  onPick: (source: Choice) => void
  onDrag: (source: Choice | null) => void
}) {
  const [search, setSearch] = useState('')
  const [from, setFrom] = useState('photos')
  const album = albums.find(a => a.immich_album_id === from)
  const live = from === 'live'
  const { items, pager, pending, error, retry } = useContentPage({
    kind: live ? 'live' : 'photo', album: album?.immich_album_id, search, perPage: 14,
  })
  const rotation = album ? albumChoice(album, albums) : localRotationChoice()

  function actions(source: Choice) {
    return {
      draggable: true,
      'aria-label': 'Schedule ' + source.title,
      title: source.title,
      onClick: () => onPick(source),
      onDragStart: (event: React.DragEvent) => {
        event.dataTransfer.effectAllowed = 'copy'
        event.dataTransfer.setData(plannerDragType, 'item')
        onDrag(source)
      },
      onDragEnd: () => onDrag(null),
    }
  }

  function source(id: string, label: string) {
    return <button type="button" key={id} aria-pressed={from === id || (id === 'photos' && !live && !album)} onClick={() => setFrom(id)}
      className="min-h-11 max-w-full truncate rounded-full bg-stone-100 px-3.5 font-semibold hover:bg-tint aria-pressed:bg-action aria-pressed:text-on-action">{label}</button>
  }

  const tile = 'aspect-5/3 min-w-0 cursor-grab! overflow-hidden hover:ring-2 hover:ring-action active:cursor-grabbing!'
  return <section aria-label="Add to the day" className="space-y-3 rounded-[1.25rem] bg-surface p-4 sm:p-5">
    <div className="flex flex-wrap items-baseline justify-between gap-x-4">
      <h2 className="text-xl font-bold">Add to the day</h2>
      <p className="mr-auto text-sm text-stone-500 max-lg:hidden">Click one or drag it to a time</p>
      <button type="button" className="flex items-center gap-1 font-semibold text-action hover:underline" onClick={onAdd}><Plus size={17} /> New content</button>
    </div>
    <div role="group" aria-label="Choose from" className="flex flex-wrap gap-1.5">
      {source('photos', 'All photos')}
      {source('live', 'Widgets & webpages')}
      {albums.length <= 6 ? albums.map(a => source(a.immich_album_id, albumLabel(a, albums)))
        : <select aria-label="Choose an album" value={album ? from : ''} onChange={e => setFrom(e.target.value || 'photos')}
            className={'min-h-11 max-w-full truncate rounded-full px-3.5 font-semibold ' + (album ? 'bg-action text-on-action' : 'bg-stone-100')}>
            <option value="">Album from Immich…</option>
            {albums.map(a => <option key={a.id} value={a.immich_album_id}>{albumLabel(a, albums)}</option>)}
          </select>}
    </div>
    <div className="flex items-center gap-2">
      <label className="relative min-w-0 flex-1">
        <Search className="pointer-events-none absolute top-1/2 left-3.5 size-4 -translate-y-1/2 text-stone-500" />
        <input aria-label="Search content to add" type="search" value={search} onChange={e => setSearch(e.target.value)}
          placeholder={live ? 'Search widgets and webpages' : 'Search photos'}
          className="h-11 w-full rounded-full bg-stone-100 pr-3 pl-9.5 placeholder:text-stone-500" />
      </label>
      {pager.last > 1 && <div className="flex shrink-0 items-center text-sm text-stone-500">
        <button type="button" className="gallery-action" aria-label="Previous content" disabled={pager.page <= 1}
          onClick={() => pager.go(pager.page - 1)}><ChevronLeft size={18} /></button>
        <span aria-live="polite">{pager.page}/{pager.last}</span>
        <button type="button" className="gallery-action" aria-label="Next content" disabled={pager.page >= pager.last}
          onClick={() => pager.go(pager.page + 1)}><ChevronRight size={18} /></button>
      </div>}
    </div>
    <div className="grid grid-cols-[repeat(auto-fill,minmax(6.25rem,1fr))] gap-2.5">
      {!live && !search && <button type="button" {...actions(rotation)}
        className={tile + ' flex flex-col items-center justify-center gap-1 bg-tint p-1 text-sm leading-none font-semibold'}>
        <Repeat size={18} />{album ? 'Whole album' : 'Rotate photos'}
      </button>}
      {items.map(item => <button type="button" key={item.id} {...actions(itemChoice(item))} className={tile + ' bg-stone-100'}>
        <img alt="" draggable={false} loading="lazy" src={item.thumbnail_url} className="size-full object-cover" />
      </button>)}
    </div>
    {error ? <Notice error retry={() => retry()}>Could not load the Library.</Notice>
      : pending ? <p role="status" className="text-sm text-stone-500">Loading…</p>
        : !items.length && <p className="text-sm text-stone-500">{search
          ? <>No matching items. <button type="button" className="text-action underline" onClick={() => setSearch('')}>Clear search</button></>
          : live ? 'Add a widget or webpage in the Library first.'
            : album ? 'Photos appear here after the album syncs.' : 'Add photos in the Library first.'}</p>}
  </section>
}
