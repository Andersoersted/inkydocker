import { useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import {
  CloudSun,
  Crop,
  Globe,
  Heart,
  Image as ImageIcon,
  Plus,
  RefreshCw,
  Search,
  Send,
  Trash2,
} from 'lucide-react'
import { api, type ContentItem, type Device, type LocalAlbum } from '../api/client'
import { ImmichAlbums, useImmichAlbums } from '../components/ImmichAlbums'
import { DisplayBar } from '../components/DisplayBar'
import { ContentPager, useContentPage } from '../components/ContentPage'

interface LibraryPageProps {
  devices: Device[]
  selectedDeviceId: number | null
  onSelectDevice: (id: number) => void
  onRotateAlbum: (album: LocalAlbum) => void
  onOpenAdd: () => void
  onOpenCrop: (item: ContentItem) => void
  onGoToDisplays: () => void
  onRefreshAll: () => void
}

export function LibraryPage({
  devices,
  selectedDeviceId,
  onSelectDevice,
  onRotateAlbum,
  onOpenAdd,
  onOpenCrop,
  onGoToDisplays,
  onRefreshAll,
}: LibraryPageProps) {
  const [kindFilter, setKindFilter] = useState<'all' | 'photo' | 'webpage' | 'widget'>('all')
  const [favOnly, setFavOnly] = useState(false)
  const [album, setAlbum] = useState('')
  const albumQuery = useImmichAlbums()
  const albums = albumQuery.data ?? []
  const activeAlbum = albums.find(a => a.immich_album_id === album)
  const gridStart = useRef<HTMLDivElement>(null)
  const client = useQueryClient()
  const [search, setSearch] = useState('')
  const [sendingId, setSendingId] = useState<number | null>(null)
  const [toast, setToast] = useState<string | null>(null)

  const { items, pager, pending, error } = useContentPage({
    kind: kindFilter, favorite: favOnly, album, search, perPage: 48,
  })

  function showToast(msg: string) {
    setToast(msg)
    setTimeout(() => setToast(null), 2800)
  }

  async function handleQuickSend(item: ContentItem) {
    const targetId = selectedDeviceId ?? devices[0]?.id
    if (!targetId) {
      showToast('Add an e-ink display first')
      return
    }
    setSendingId(item.id)
    try {
      const delivery = await api.sendContent(item.id, targetId)
      const devName = devices.find((d) => d.id === targetId)?.friendly_name ?? 'display'
      if (delivery.status !== 'queued') showToast(`Sent "${item.title}" to ${devName}`)
      void client.invalidateQueries({ queryKey: ['devices'] })
    } catch (e) {
      showToast(`Error: ${(e as Error).message}`)
    } finally {
      setSendingId(null)
    }
  }

  async function handleToggleFavorite(item: ContentItem) {
    await api.updateContent(item.id, { favorite: !item.favorite })
    void client.invalidateQueries({ queryKey: ['content'] })
  }

  async function handleDelete(item: ContentItem) {
    const warning = item.filename.startsWith('immich_')
      ? `Delete “${item.title}” from InkyDocker? The original stays in Immich. A subscribed album may copy it back on the next sync.`
      : `Delete "${item.title}"?`
    if (!confirm(warning)) return
    await api.deleteContent(item.id)
    onRefreshAll()
  }

  async function handleRefreshDynamic(item: ContentItem) {
    setSendingId(item.id)
    try {
      await api.refreshContent(item.id)
      showToast(`Refreshed "${item.title}"`)
      onRefreshAll()
    } catch (e) {
      showToast(`Error: ${(e as Error).message}`)
    } finally {
      setSendingId(null)
    }
  }

  return (
    <div>
      <DisplayBar
        devices={devices}
        selectedDeviceId={selectedDeviceId}
        onSelectDevice={onSelectDevice}
        onGoToDisplays={onGoToDisplays}
      />

      {toast && (
        <div className="mb-4 rounded-xl bg-stone-900 px-4 py-2.5 text-sm text-white shadow-sm">
          {toast}
        </div>
      )}

      {albumQuery.isError && <p role="alert" className="mb-3 text-sm text-amber-800">Could not load local albums.</p>}
      {albums.length > 0 && (
        <ImmichAlbums albums={albums} selected={activeAlbum} onRotate={onRotateAlbum}
          onRefresh={onRefreshAll} onSelect={id => {
            setAlbum(id)
            setKindFilter('all')
            setFavOnly(false)
            setSearch('')
          }} />
      )}
      {album && !activeAlbum && (
        <button type="button" className="mb-4 text-sm underline" onClick={() => setAlbum('')}>Return to all items</button>
      )}

      {/* Toolbar */}
      <div ref={gridStart} className="mb-4 flex scroll-mt-4 flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {!album && (
            [
              ['all', 'All'],
              ['photo', 'Photos'],
              ['webpage', 'Webpages'],
              ['widget', 'Smart Widgets'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setKindFilter(key)}
              className={`rounded-xl px-3.5 py-1.5 text-sm font-medium transition ${
                kindFilter === key
                  ? 'bg-stone-900 text-white'
                  : 'bg-white text-stone-600 ring-1 ring-stone-200 hover:bg-stone-100'
              }`}
            >
              {label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setFavOnly((f) => !f)}
            className={`flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-sm font-medium transition ${
              favOnly
                ? 'bg-rose-500 text-white'
                : 'bg-white text-stone-600 ring-1 ring-stone-200 hover:bg-stone-100'
            }`}
          >
            <Heart className={`h-3.5 w-3.5 ${favOnly ? 'fill-white' : ''}`} />
            Favorites
          </button>
        </div>

        <div className="flex w-full items-center gap-2.5 sm:w-auto">
          <div className="relative min-w-0 flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-stone-400" />
            <input
              type="text"
              aria-label="Search Library"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search titles or AI tags..."
              className="w-full rounded-xl border border-stone-200 bg-white py-2 pr-3 pl-9 text-sm focus:border-stone-900 focus:outline-none sm:w-64"
            />
          </div>
          {!album && <button
            type="button"
            onClick={onOpenAdd}
            className="flex items-center gap-2 rounded-xl bg-stone-900 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-stone-800"
          >
            <Plus className="h-4 w-4" />
            Add Content
          </button>}
        </div>
      </div>

      {/* Grid */}
      {pending ? (
        <p role="status" className="py-12 text-center text-sm text-stone-500">Loading items…</p>
      ) : error ? (
        <p role="alert" className="py-12 text-center text-sm text-amber-800">
          Could not load the Library. <button onClick={onRefreshAll} className="underline">Retry</button>
        </p>
      ) : album && !items.length ? (
        <div className="rounded-2xl border border-dashed border-stone-300 bg-white px-4 py-12 text-center text-sm text-stone-600">
          {activeAlbum?.asset_count ? 'No photos match these filters.' : 'Add photos to this album in Immich. They will appear here after sync.'}
        </div>
      ) : !items.length ? (
        <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-stone-300 bg-white py-16 text-center">
          <ImageIcon className="mb-3 h-10 w-10 text-stone-300" />
          <p className="text-sm font-medium text-stone-700">No items match your filter</p>
          <p className="mt-1 text-xs text-stone-500">
            Upload photos, capture a webpage, or create a live weather/RSS smart widget.
          </p>
          <button
            type="button"
            onClick={onOpenAdd}
            className="mt-4 rounded-xl bg-stone-900 px-4 py-2 text-sm font-medium text-white hover:bg-stone-800"
          >
            Add First Item
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {pager.last > 1 && <div className="col-span-full"><ContentPager pager={pager} /></div>}
          {items.map((item) => (
            <div
              key={item.id}
              className="group overflow-hidden rounded-2xl border border-stone-200 bg-white shadow-2xs transition hover:border-stone-300 hover:shadow-md"
            >
              <div
                onClick={() => onOpenCrop(item)}
                className="relative aspect-[5/3] cursor-pointer overflow-hidden bg-stone-100"
              >
                <img
                  src={item.thumbnail_url}
                  alt={item.title}
                  loading="lazy"
                  className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.03]"
                />
                <span className="absolute top-2.5 left-2.5 flex items-center gap-1 rounded-lg bg-stone-950/70 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-xs">
                  {item.kind === 'photo' && <ImageIcon className="h-3 w-3" />}
                  {item.kind === 'webpage' && <Globe className="h-3 w-3" />}
                  {item.kind === 'widget' && <CloudSun className="h-3 w-3" />}
                  {item.kind}
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    handleToggleFavorite(item)
                  }}
                  className="absolute top-2.5 right-2.5 rounded-lg bg-white/90 p-1.5 text-stone-600 shadow-xs transition hover:bg-white"
                  title="Toggle favorite"
                >
                  <Heart
                    className={`h-3.5 w-3.5 ${item.favorite ? 'fill-rose-500 text-rose-500' : ''}`}
                  />
                </button>
              </div>

              <div className="p-3.5">
                <h3 className="truncate text-sm font-semibold text-stone-900">{item.title}</h3>
                <div className="mt-1.5 flex min-h-[22px] flex-wrap gap-1">
                  {item.tags.slice(0, 4).map((tag) => (
                    <span
                      key={tag}
                      className="rounded-md bg-stone-100 px-1.5 py-0.5 text-[11px] text-stone-600"
                    >
                      {tag}
                    </span>
                  ))}
                  {item.tags.length === 0 && (
                    <span className="text-[11px] text-stone-400">No tags yet</span>
                  )}
                </div>

                <div className="mt-3 flex items-center gap-1.5 border-t border-stone-100 pt-3">
                  <button
                    type="button"
                    disabled={sendingId === item.id}
                    onClick={() => handleQuickSend(item)}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-stone-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-stone-800 disabled:opacity-50"
                  >
                    <Send className="h-3.5 w-3.5" />
                    {sendingId === item.id ? 'Sending…' : 'Send'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenCrop(item)}
                    title="Crop & Edit"
                    className="rounded-xl border border-stone-200 p-1.5 text-stone-600 hover:bg-stone-100"
                  >
                    <Crop className="h-4 w-4" />
                  </button>
                  {item.kind !== 'photo' && (
                    <button
                      type="button"
                      disabled={sendingId === item.id}
                      onClick={() => handleRefreshDynamic(item)}
                      title="Refresh"
                      className="rounded-xl border border-stone-200 p-1.5 text-stone-600 hover:bg-stone-100"
                    >
                      <RefreshCw className="h-4 w-4" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDelete(item)}
                    title="Delete"
                    className="rounded-xl border border-stone-200 p-1.5 text-stone-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            </div>
          ))}
          {pager.last > 1 && <div className="col-span-full">
            <ContentPager pager={pager} onNavigate={() => gridStart.current?.scrollIntoView()} />
          </div>}
        </div>
      )}
    </div>
  )
}
