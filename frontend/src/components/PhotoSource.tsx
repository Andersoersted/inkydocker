import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, type ContentItem } from '../api/client'

export interface Source {
  mode: 'all' | 'picked' | 'immich'
  album: string
  ids: number[]
  tag: string
  favorites: boolean
}

export function PhotoSource({ photos, source, onChange }: {
  photos: ContentItem[]
  source: Source
  onChange: (source: Source) => void
}) {
  const [search, setSearch] = useState('')
  const albums = useQuery({
    queryKey: ['immich-subscriptions'],
    queryFn: () => api.listImmichSubscriptions().then(r => r.subscriptions.filter(s => s.enabled)),
    enabled: source.mode === 'immich',
    staleTime: 0,
  })
  const update = (patch: Partial<Source>) => onChange({ ...source, ...patch })
  const matches = photos.filter(photo =>
    [photo.title, ...photo.tags].join(' ').toLowerCase().includes(search.trim().toLowerCase()),
  )
  return (
    <fieldset className="space-y-3 rounded-xl border border-stone-200 bg-stone-50 p-3">
      <legend className="sr-only">Photos to rotate</legend>
      <div className="grid grid-cols-3 gap-1 text-xs font-medium">
        {([['all', 'All photos'], ['picked', 'Pick photos'], ['immich', 'Immich album']] as const).map(([mode, label]) => (
          <button type="button" key={mode} aria-pressed={source.mode === mode} onClick={() => update({ mode })}
            className={`rounded-lg border py-2 ${mode === source.mode ? 'border-stone-900 bg-stone-900 text-white' : 'border-stone-200 bg-white hover:bg-stone-100'}`}>
            {label}
          </button>
        ))}
      </div>
      {source.mode === 'picked' && (
        <>
          <input type="search" aria-label="Find photos" placeholder="Search titles and tags" value={search}
            onChange={event => setSearch(event.target.value)} className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm" />
          <div className="grid max-h-48 grid-cols-3 gap-2 overflow-auto sm:grid-cols-4">
            {matches.map(photo => {
              const index = source.ids.indexOf(photo.id)
              const selected = index !== -1
              return (
                <button key={photo.id} type="button" aria-pressed={selected} aria-label={photo.title}
                  onClick={() => update({ ids: selected ? source.ids.filter(id => id !== photo.id) : [...source.ids, photo.id] })}
                  className={`relative overflow-hidden rounded-lg border-2 ${selected ? 'border-indigo-600' : 'border-transparent'}`}>
                  <img className="aspect-[5/3] w-full object-cover" alt="" loading="lazy" src={photo.thumbnail_url} />
                  <span className="block truncate bg-white p-1 text-[11px]">{photo.title}</span>
                  {selected && <span className="absolute top-1 left-1 rounded-full bg-indigo-600 px-2 py-0.5 text-xs text-white">{index + 1}</span>}
                </button>
              )
            })}
          </div>
          <p className="text-xs text-stone-600">{source.ids.length} selected · Photos play in the order you pick them.</p>
        </>
      )}
      {source.mode === 'immich' && (
        <>
          <select aria-label="Subscribed Immich album" required value={source.album}
            onChange={event => update({ album: event.target.value })}
            className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm">
            <option value="">Select a subscribed album</option>
            {albums.data?.map(sub => (
              <option key={sub.id} value={sub.immich_album_id}>{sub.name} ({sub.asset_count} photos)</option>
            ))}
          </select>
          <p className="text-xs text-stone-600">{albums.isError ? 'Could not load albums.' : albums.data?.length
            ? 'Album changes appear after the next sync.'
            : 'Subscribe to an album in Settings → Immich Album Sync.'}</p>
        </>
      )}
      {source.mode === 'all' && (
        <input type="text" aria-label="Optional tag filter" value={source.tag} onChange={e => update({ tag: e.target.value })}
          placeholder="Optional tag filter, e.g. family" className="w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm" />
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
