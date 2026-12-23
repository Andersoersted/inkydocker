import { useState } from 'react'
import { albumLabel, useImmichAlbums } from './ImmichAlbums'
import { Notice } from './Feedback'
import { ContentPager, useContentPage } from './ContentPage'

export interface Source {
  mode: 'all' | 'picked' | 'immich'
  album: string
  ids: number[]
  tag: string
  favorites: boolean
}

export function PhotoSource({ source, onChange }: {
  source: Source
  onChange: (source: Source) => void
}) {
  const [search, setSearch] = useState('')
  const [album, setAlbum] = useState('')
  const albums = useImmichAlbums(source.mode !== 'all')
  const update = (patch: Partial<Source>) => onChange({ ...source, ...patch })
  const photos = useContentPage({ kind: 'photo', search, album, enabled: source.mode === 'picked' })
  return (
    <fieldset className="space-y-3 rounded-xl border border-stone-200 bg-stone-50 p-3">
      <legend className="sr-only">Photos to rotate</legend>
      <div className="grid grid-cols-3 gap-1 text-xs font-medium">
        {([['all', 'All photos'], ['picked', 'Pick photos'], ['immich', 'Immich album']] as const).map(([mode, label]) => (
          <button type="button" key={mode} aria-pressed={source.mode === mode} onClick={() => update({ mode })}
            className={`rounded-lg border py-2 ${mode === source.mode ? 'border-action bg-action text-on-action' : 'border-stone-200 bg-surface hover:bg-stone-100'}`}>
            {label}
          </button>
        ))}
      </div>
      {source.mode === 'picked' && (
        <>
          {!!albums.data?.length && <select aria-label="Show photos from" value={album} onChange={event => setAlbum(event.target.value)}
            className="w-full rounded-lg border border-stone-300 bg-surface px-3 py-2 text-sm">
            <option value="">All photos</option>
            {albums.data.map(a => <option key={a.id} value={a.immich_album_id}>{albumLabel(a, albums.data)}</option>)}
          </select>}
          <input type="search" aria-label="Find photos" placeholder="Search titles or tags" value={search}
            onChange={event => setSearch(event.target.value)} className="w-full rounded-lg border border-stone-300 bg-surface px-3 py-2 text-sm" />
          {photos.error ? <Notice error retry={() => photos.retry()}>Could not load photos.</Notice> : photos.pending
            ? <p>Loading photos…</p> : !photos.items.length && <p>{search || album
              ? <>No matching photos. <button type="button" className="text-action underline" onClick={() => { setSearch(''); setAlbum('') }}>Clear filters</button></>
              : 'Add photos in Library first.'}</p>}
          <div key={photos.pager.page} className="grid max-h-48 grid-cols-3 gap-2 overflow-auto sm:grid-cols-4">
            {photos.items.map(photo => {
              const index = source.ids.indexOf(photo.id)
              const selected = index !== -1
              return (
                <button key={photo.id} type="button" aria-pressed={selected} aria-label={photo.title}
                  onClick={() => update({ ids: selected ? source.ids.filter(id => id !== photo.id) : [...source.ids, photo.id] })}
                  className={`relative overflow-hidden rounded-lg border-2 ${selected ? 'border-action' : 'border-transparent'}`}>
                  <img className="aspect-[5/3] w-full object-cover" alt="" loading="lazy" src={photo.thumbnail_url} />
                  <span className="block truncate bg-surface p-1 text-[11px]">{photo.title}</span>
                  {selected && <span className="absolute top-1 left-1 rounded-full bg-action px-2 py-0.5 text-xs text-on-action">{index + 1}</span>}
                </button>
              )
            })}
          </div>
          <ContentPager pager={photos.pager} />
          <p className="text-xs text-stone-600">{source.ids.length} selected · Photos play in the order you pick them.</p>
        </>
      )}
      {source.mode === 'immich' && (
        <>
          <select aria-label="Subscribed Immich album" required value={source.album}
            onChange={event => update({ album: event.target.value })}
            className="w-full rounded-lg border border-stone-300 bg-surface px-3 py-2 text-sm">
            <option value="">Select a subscribed album</option>
            {albums.data?.map(sub => (
              <option key={sub.id} value={sub.immich_album_id}>{albumLabel(sub, albums.data ?? [])} ({sub.asset_count} {sub.asset_count === 1 ? 'photo' : 'photos'})</option>
            ))}
          </select>
          {albums.isError ? <Notice error retry={() => albums.refetch()}>Could not load albums.</Notice>
            : <p className="text-xs text-stone-600">{albums.isPending ? 'Loading albums…' : albums.data?.length
              ? 'Added and removed photos update the rotation after each sync.'
              : 'Subscribe to an album in Settings → Immich Album Sync.'}</p>}
        </>
      )}
      {source.mode === 'all' && (
        <input type="text" aria-label="Optional tag filter" value={source.tag} onChange={e => update({ tag: e.target.value })}
          placeholder="Optional tag filter, e.g. family" className="w-full rounded-lg border border-stone-300 bg-surface px-3 py-2 text-sm" />
      )}
      {source.mode !== 'picked' && (
        <label className="flex items-center gap-2 text-xs text-stone-700">
          <input type="checkbox" checked={source.favorites} onChange={e => update({ favorites: e.target.checked })} />
          Favorites only
        </label>
      )}
    </fieldset>
  )
}
