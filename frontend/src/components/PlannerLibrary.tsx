import { Notice } from './Feedback'
import { useState } from 'react'
import { ChevronLeft, ChevronRight, GripVertical, Images, Plus, Search, X } from 'lucide-react'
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

export function PlannerLibrary({ albums, onAdd, onPick, onDrag }: {
  albums: LocalAlbum[]
  onAdd: () => void
  onPick: (source: Choice) => void
  onDrag: (source: Choice | null) => void
}) {
  const [search, setSearch] = useState<string | null>(null)
  const photos = useContentPage({ kind: 'photo', search: search ?? '', perPage: 6 })
  const live = useContentPage({ kind: 'live', search: search ?? '', perPage: 3 })
  const filtered = albums.filter(a => a.name.toLowerCase().includes(search?.toLowerCase().trim() ?? ''))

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

  function heading(name: string, page?: typeof photos) {
    const pager = page?.pager
    return <div className="flex items-center justify-between gap-1">
      <h3 className="text-sm font-semibold text-stone-700">{name}</h3>
      {pager && pager.last > 1 && <div className="flex items-center text-xs text-stone-500">
        <button type="button" className="gallery-action" aria-label={'Previous ' + name} disabled={pager.page <= 1}
          onClick={() => pager.go(pager.page - 1)}><ChevronLeft size={16} /></button>
        <span>{pager.page}/{pager.last}</span>
        <button type="button" className="gallery-action" aria-label={'Next ' + name} disabled={pager.page >= pager.last}
          onClick={() => pager.go(pager.page + 1)}><ChevronRight size={16} /></button>
      </div>}
    </div>
  }

  const row = 'flex w-full cursor-grab! items-center gap-3 rounded-xl p-1.5 text-left text-sm hover:bg-tint active:cursor-grabbing!'
  return <aside aria-label="Schedule library" className="min-w-0 space-y-4 rounded-2xl bg-surface p-4 sm:p-5">
    <div className="flex items-center gap-1">
      <h2 className="mr-auto text-lg font-semibold">Library</h2>
      <button type="button" className="gallery-action" aria-label={search === null ? 'Search library' : 'Close search'}
        onClick={() => setSearch(search === null ? '' : null)}>{search === null ? <Search size={17} /> : <X size={17} />}</button>
      <button type="button" className="flex min-h-9 items-center gap-1 rounded-lg px-2 text-sm font-medium text-action hover:bg-tint"
        onClick={onAdd}><Plus size={16} /> Add</button>
    </div>
    {search !== null && <input autoFocus aria-label="Search library" type="search" value={search}
      onChange={e => setSearch(e.target.value)} placeholder="Search albums and content"
      className="w-full rounded-xl border border-stone-200 bg-surface p-2 text-sm" />}
    {!!filtered.length && <section className="space-y-1">
      {heading('Albums')}
      <div className="max-h-48 overflow-y-auto">
        {filtered.map(album => {
          const choice = albumChoice(album, albums)
          return <button type="button" key={album.id} {...actions(choice)} className={row}>
            {choice.thumbnail ? <img draggable={false} loading="lazy" alt="" src={choice.thumbnail} className="h-11 w-14 rounded-lg object-cover" />
              : <Images className="w-14 text-stone-500" />}
            <span className="min-w-0 flex-1">
              <span className="block truncate font-medium">{choice.title}</span>
              <span className="text-xs text-stone-500">{album.asset_count} photos</span>
            </span>
            <GripVertical size={17} className="shrink-0 text-stone-400" />
          </button>
        })}
      </div>
    </section>}
    {!!photos.items.length && <section className="space-y-2">
      {heading('Photos', photos)}
      <button type="button" {...actions(localRotationChoice())} className={row}>
        <span className="flex h-10 w-14 shrink-0 items-center justify-center rounded-lg bg-stone-100 text-stone-600">
          <Images size={20} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate font-medium">Rotate library photos</span>
          <span className="text-xs text-stone-500">Cycle multiple images</span>
        </span>
        <GripVertical size={17} className="shrink-0 text-stone-400" />
      </button>
      <div className="grid grid-cols-3 gap-2">
        {photos.items.map(item => <button type="button" key={item.id} {...actions(itemChoice(item))}
          className="aspect-5/3 cursor-grab! overflow-hidden rounded-lg hover:ring-2 hover:ring-action">
          <img alt="" draggable={false} src={item.thumbnail_url} className="size-full object-cover" />
        </button>)}
      </div>
    </section>}
    {!!live.items.length && <section className="space-y-1">
      {heading('Widgets & webpages', live)}
      {live.items.map(item => <button type="button" key={item.id} {...actions(itemChoice(item))} className={row}>
        <img alt="" draggable={false} src={item.thumbnail_url} className="h-9 w-12 rounded-md object-cover"/>
        <span className="min-w-0 flex-1 truncate font-medium">{item.title}</span>
        <GripVertical size={17} className="shrink-0 text-stone-400" />
      </button>)}
    </section>}
    {(photos.error || live.error) && <Notice error retry={() => {
      if (photos.error) void photos.retry()
      if (live.error) void live.retry()
    }}>Could not load the Library.</Notice>}
    {!photos.error && !live.error && !filtered.length && !photos.items.length && !live.items.length && !photos.pending && !live.pending &&
      <p className="text-sm text-stone-500">{search ? <>No matching items. <button type="button" className="text-action underline" onClick={() => setSearch('')}>Clear filters</button></> : 'Add photos, widgets or webpages to get started.'}</p>}
  </aside>
}
