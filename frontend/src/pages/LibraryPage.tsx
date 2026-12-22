import { useConfirmation } from '../components/Dialog'
import { useFeedback, Notice } from '../components/Feedback'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft, Check, CloudSun, Crop, Ellipsis, Globe, Heart, Image as ImageIcon, Plus, RefreshCw, Search, Send, Trash2,
} from 'lucide-react'
import { api, type ContentItem, type Device, type LocalAlbum } from '../api/client'
import { ImmichAlbums, useImmichAlbums } from '../components/ImmichAlbums'
import { DisplayBar } from '../components/DisplayBar'
import { DisplayWorkspace, PiStatus } from '../components/DisplayWorkspace'
import { ContentPager, useContentPage } from '../components/ContentPage'

interface LibraryPageProps {
  position: React.RefObject<{ search: string; kind: string; favorite: boolean; album: string; page: number; scroll: number }>
  startInRoom: boolean
  displaysLoaded: boolean
  devices: Device[]
  selectedDeviceId: number | null
  onSelectDevice: (id: number) => void
  onRotateAlbum: (album: LocalAlbum) => void
  onOpenAdd: () => void
  onOpenCrop: (item: ContentItem) => void
  onGoToDisplays: () => void
  onGoToSchedule: (id: number) => void
  onRefreshAll: () => void
}

const kinds = [['all', 'All'], ['photo', 'Photos'], ['widget', 'Smart Widgets'], ['webpage', 'Webpages']] as const
const filterStyle = 'min-h-9 rounded-lg px-2 text-xs font-medium text-stone-600 hover:bg-stone-100 aria-pressed:bg-tint aria-pressed:font-semibold aria-pressed:text-action sm:px-3 sm:text-sm'
const primary = 'inline-flex items-center gap-1.5 rounded-lg bg-action px-3.5 py-2.5 text-sm font-semibold text-on-action hover:bg-action-hover'

interface Focus {
  itemId?: number
  fromRoom: boolean
}

export function LibraryPage({
  position, displaysLoaded, devices, selectedDeviceId, onSelectDevice, onRotateAlbum, onOpenAdd, onOpenCrop, onGoToDisplays,
  onGoToSchedule, onRefreshAll, startInRoom,
}: LibraryPageProps) {
  const [kindFilter, setKindFilter] = useState(kinds.find(([kind]) => kind === position.current.kind)?.[0] ?? 'all')
  const [favOnly, setFavOnly] = useState(position.current.favorite)
  const [album, setAlbum] = useState(position.current.album)
  const [search, setSearch] = useState(position.current.search)
  const restore = useRef(startInRoom ? 0 : position.current.scroll)
  const { ask, dialog } = useConfirmation()
  const feedback = useFeedback()
  const [focus, setFocus] = useState<Focus | null>(startInRoom ? { fromRoom: true } : null)
  const [piId, setPiId] = useState<number>()
  const [moreId, setMoreId] = useState<number>()
  const [sendingId, setSendingId] = useState<number | null>(null)
  const gridStart = useRef<HTMLDivElement>(null)
  const client = useQueryClient()
  const albumQuery = useImmichAlbums()
  const albums = albumQuery.data ?? []
  const activeAlbum = albums.find(a => a.immich_album_id === album)
  const activeDevice = devices.find(d => d.id === selectedDeviceId)
  const pi = devices.find(d => d.id === piId)
  // Preview, crop, scheduling and quick send must use the same target, even
  // after choosing a different display in Crop Studio.
  const room = focus ? activeDevice : undefined
  const { data: runs } = useQuery({
    queryKey: ['schedules', 'upcoming'],
    queryFn: api.upcomingRuns,
    select: data => data.runs.map(run => ({ ...run, timezone: data.timezone })),
    enabled: devices.length > 0 && !pi,
  })
  const { items, pager, pending, error, retry } = useContentPage({
    kind: kindFilter, favorite: favOnly, album, search, perPage: 48, enabled: !pi, initialPage: position.current.page,
  })
  const selection = useQuery({
    queryKey: ['content', 'item', focus?.itemId],
    queryFn: () => api.getContent(focus!.itemId!).then(r => r.item),
    enabled: !!room && !!focus?.itemId,
    retry: false,
  })

  useLayoutEffect(() => {
    Object.assign(position.current, { kind: kindFilter, search, favorite: favOnly, album, page: pager.page })
  }, [position, kindFilter, search, favOnly, album, pager.page])

  useLayoutEffect(() => {
    if (pi || pending) return
    if (restore.current) window.scrollTo(0, restore.current)
    restore.current = 0
    const remember = () => { position.current.scroll = window.scrollY }
    remember()
    window.addEventListener('scroll', remember)
    return () => window.removeEventListener('scroll', remember)
  }, [pi, pending, position])

  function viewPi(id: number) {
    onSelectDevice(id)
    restore.current = window.scrollY
    setPiId(id)
    window.scrollTo(0, 0)
  }

  useEffect(() => {
    if (moreId === undefined) return
    function dismiss(event: Event) {
      if (event.target instanceof Element && !event.target.closest('.gallery-more, .image-actions')) setMoreId(undefined)
    }
    document.addEventListener('pointerdown', dismiss)
    document.addEventListener('focusin', dismiss)
    return () => {
      document.removeEventListener('pointerdown', dismiss)
      document.removeEventListener('focusin', dismiss)
    }
  }, [moreId])

  function openRoom(id: number) {
    onSelectDevice(id)
    setFocus({ fromRoom: true })
    window.scrollTo(0, 0)
  }

  function preview(item: ContentItem) {
    if (!activeDevice) return onOpenCrop(item)
    onSelectDevice(activeDevice.id)
    setFocus({ itemId: item.id, fromRoom: !!room && !!focus?.fromRoom })
    if (!room || window.innerWidth < 768) window.scrollTo(0, 0)
  }

  function cancelPreview() {
    setFocus(current => current?.fromRoom ? { fromRoom: true } : null)
  }

  async function handleQuickSend(item: ContentItem) {
    if (!activeDevice) {
      feedback.failure('Choose a display first.')
      return
    }
    setSendingId(item.id)
    try {
      const delivery = await api.sendContent(item.id, activeDevice.id)
      feedback.success((delivery.status === 'queued' ? 'Queued for ' : 'Sent to ') + activeDevice.friendly_name)
      void client.invalidateQueries({ queryKey: ['devices'] })
      if (focus?.itemId === item.id) {
        setFocus(current => current !== focus ? current :
          current.fromRoom ? { fromRoom: true } : null)
      }
    } catch (e) {
      feedback.failure(e)
    } finally {
      setSendingId(null)
    }
  }

  async function handleToggleFavorite(item: ContentItem) {
    try {
      await api.updateContent(item.id, { favorite: !item.favorite })
      void client.invalidateQueries({ queryKey: ['content'] })
    } catch (e) {
      feedback.failure(e)
    }
  }

  function handleDelete(item: ContentItem) {
    ask({
      question: `Delete “${item.title}” from InkyDocker?`,
      detail: item.filename.startsWith('immich_')
        ? 'The original stays in Immich. A subscribed album may copy it back on the next sync.' : undefined,
      action: 'Delete', destructive: true,
      proceed: async () => {
        try {
          await api.deleteContent(item.id)
          setFocus(current => current?.itemId === item.id ? null : current)
          onRefreshAll()
          feedback.success('Item deleted')
        } catch (e) { feedback.failure(e) }
      },
    })
  }

  async function handleRefreshDynamic(item: ContentItem) {
    setSendingId(item.id)
    try {
      await api.refreshContent(item.id)
      feedback.success(`Refreshed “${item.title}”`)
      onRefreshAll()
    } catch (e) {
      feedback.failure(e)
    } finally {
      setSendingId(null)
    }
  }

  if (pi) return <PiStatus device={pi} onBack={() => setPiId(undefined)} />

  return (
    <div>
      {displaysLoaded && (room ? (
        <button type="button" className="mb-4 inline-flex items-center gap-1 text-sm font-semibold text-action"
          onClick={() => setFocus(null)}><ArrowLeft className="size-4" /> All displays</button>
      ) : (
        <DisplayBar devices={devices} selectedDeviceId={selectedDeviceId} runs={runs}
          onSelectDevice={openRoom} onViewPi={viewPi} onGoToDisplays={onGoToDisplays} />
      ))}
      {dialog}
      {feedback.toast}
      <div className={room ? 'room-layout' : undefined}>
        {room && focus && (
          focus.itemId && !selection.data ? (
            <div className="mb-4 rounded-xl bg-surface p-6 text-sm">
              {selection.isError ? <Notice error retry={() => selection.refetch()}>Could not load this item.</Notice>
                : <p role="status">Loading preview…</p>}
              {selection.isError && <button className="ml-3 text-action underline" onClick={cancelPreview}>Cancel</button>}
            </div>
          ) : (
            <DisplayWorkspace
              device={room} devices={devices} item={selection.data} version={selection.dataUpdatedAt}
              run={runs && (runs.find(r => r.device_id === room.id) ?? null)} sending={sendingId !== null}
              onSelectDevice={onSelectDevice}
              onCancel={cancelPreview} onOpenCrop={onOpenCrop} onSend={handleQuickSend}
              onFavorite={handleToggleFavorite}
              onViewPi={viewPi} onSchedule={() => onGoToSchedule(room.id)}
            />
          )
        )}
        <section className="min-w-0" aria-label="Content library">
          <div className="mb-4 flex items-center justify-between gap-3">
            <h1 className={room ? 'text-2xl font-semibold' : 'text-2xl font-semibold sm:text-3xl'}>Library</h1>
            {!album && <button type="button" onClick={onOpenAdd} className={primary}>
              <Plus className="size-4" /> Add Content
            </button>}
          </div>
          {albumQuery.isError && <Notice error retry={() => albumQuery.refetch()}>Could not load local albums.</Notice>}
          {albums.length > 0 && (
            <ImmichAlbums albums={albums} selected={activeAlbum} onRotate={album => activeDevice ? onRotateAlbum(album) : feedback.failure("Choose a display first.")}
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
          <div ref={gridStart} className="gallery-tools mb-5 scroll-mt-32 sm:scroll-mt-24">
            <div className="flex flex-wrap items-center gap-0.5">
              {!album && (room ? (
                <select className="rounded-lg border border-stone-200 bg-surface px-2 py-2 text-sm" aria-label="Content type"
                  value={kindFilter} onChange={e => setKindFilter(e.target.value as typeof kindFilter)}>
                  {kinds.map(([key, title]) => <option key={key} value={key}>{key === 'all' ? 'All content' : title}</option>)}
                </select>
              ) : kinds.map(([key, label]) => (
                <button key={key} type="button" aria-pressed={kindFilter === key} className={filterStyle}
                  onClick={() => setKindFilter(key)}>
                  {key === 'widget' && <span className="hidden sm:inline">Smart </span>}{key === 'widget' ? 'Widgets' : label}
                </button>
              )))}
              <button type="button" aria-label="Favorites" title="Favorites" aria-pressed={favOnly}
                onClick={() => setFavOnly(f => !f)} className={filterStyle + ' flex items-center gap-1.5'}>
                <Heart className={`size-4 ${favOnly ? 'fill-rose-500 text-rose-500' : ''}`} />
                {(!room || album) && <span className="hidden min-[380px]:inline">Favorites</span>}
              </button>
            </div>
            <label className={room ? 'relative min-w-32 flex-1' : 'relative w-full sm:w-auto'}>
              <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-stone-500" />
              <input type="text" aria-label="Search Library" value={search} onChange={e => setSearch(e.target.value)}
                placeholder="Search titles or AI tags…"
                className="w-full rounded-lg border border-stone-200 bg-surface py-2 pr-3 pl-9 text-sm placeholder:text-stone-500 focus:border-action sm:w-56" />
            </label>
          </div>
          {pending ? (
            <p role="status" className="py-12 text-center text-sm text-stone-500">Loading items…</p>
          ) : error ? (
            <Notice error retry={() => retry()}>Could not load the Library.</Notice>
          ) : album && !items.length && !favOnly && !search ? (
            <div className="rounded-2xl border border-dashed border-stone-300 bg-surface px-4 py-12 text-center text-sm text-stone-600">
              {activeAlbum?.asset_count ? 'No photos match these filters.' : 'Add photos to this album in Immich. They will appear here after sync.'}
            </div>
          ) : !items.length && (search || favOnly || kindFilter !== 'all') ? (
            <div className="rounded-2xl border border-dashed border-stone-300 bg-surface p-8 text-center text-sm">
              <p>No items match these filters.</p>
              <button type="button" className="control mt-3" onClick={() => {
                setSearch('')
                setFavOnly(false)
                setKindFilter('all')
              }}>Clear filters</button>
            </div>
          ) : !items.length ? (
            <div className="flex flex-col items-center rounded-2xl border border-dashed border-stone-300 bg-surface p-8 text-center">
              <ImageIcon className="mb-3 size-10 text-stone-400" />
              <p className="text-sm font-medium text-stone-700">Your Library is empty</p>
              <p className="mt-1 mb-4 text-xs text-stone-500">Upload photos, capture a webpage, or create a live weather/RSS smart widget.</p>
              <button type="button" onClick={onOpenAdd} className={primary}>Add First Item</button>
            </div>
          ) : (
            <>
              {pager.last > 1 && <div className="mb-4"><ContentPager pager={pager} /></div>}
              <div className="gallery-grid">
                {items.map(item => (
                  <article key={item.id} className="gallery-tile min-w-0" onKeyDown={event => {
                    if (event.key === 'Escape') setMoreId(undefined)
                  }}>
                    <div className="relative">
                      <button type="button" aria-label={'Preview ' + item.title} aria-pressed={room && focus?.itemId === item.id}
                        onClick={() => preview(item)}
                        className="block aspect-5/3 w-full overflow-hidden rounded-xl bg-stone-100 transition hover:ring-2 hover:ring-action aria-pressed:ring-2 aria-pressed:ring-action aria-pressed:ring-offset-2 aria-pressed:ring-offset-stone-50">
                        <img src={item.thumbnail_url} alt={item.title} loading="lazy" className="size-full object-cover" />
                        {room && focus?.itemId === item.id && <span className="absolute top-2 left-2 rounded-full bg-action p-1 text-on-action"><Check className="size-4" /></span>}
                      </button>
                    </div>
                    <div className="gallery-caption relative mt-1 flex items-center">
                      <h3 title={item.title} className="mr-auto flex min-w-0 items-center gap-1 text-sm font-semibold">
                        {item.kind === 'webpage' && <Globe className="size-4 shrink-0 text-stone-500" />}
                        {item.kind === 'widget' && <CloudSun className="size-4 shrink-0 text-stone-500" />}
                        <span className="truncate">{item.title}</span>
                      </h3>
                      <button type="button" aria-label={sendingId === item.id ? 'Sending…' : activeDevice ? 'Send to ' + activeDevice.friendly_name : 'Send'}
                        title={activeDevice ? 'Send to ' + activeDevice.friendly_name : 'Send'}
                        disabled={sendingId !== null || !activeDevice} onClick={() => handleQuickSend(item)}
                        className="gallery-action shrink-0 disabled:opacity-50">
                        {sendingId === item.id ? <RefreshCw className="size-4 animate-spin" /> : <Send className="size-4" />}
                      </button>
                      <button type="button" onClick={() => handleToggleFavorite(item)} title="Toggle favorite"
                        aria-pressed={item.favorite} className="gallery-action shrink-0">
                        <Heart className={item.favorite ? 'size-4 fill-rose-500 text-rose-500' : 'size-4'} />
                      </button>
                      <button type="button" aria-label={'More actions for ' + item.title} aria-expanded={moreId === item.id}
                        onClick={() => setMoreId(moreId === item.id ? undefined : item.id)}
                        className="gallery-action gallery-more aria-expanded:bg-tint aria-expanded:text-action">
                        <Ellipsis className="size-5" />
                      </button>
                      <div className="image-actions absolute right-1 bottom-full mb-2 rounded-lg bg-surface/95 shadow-sm transition-opacity"
                        onClick={() => setMoreId(undefined)}>
                        <button type="button" onClick={() => onOpenCrop(item)} title="Crop & Edit" className="gallery-action">
                          <Crop className="size-4" />
                        </button>
                        {item.kind !== 'photo' && (
                          <button type="button" disabled={sendingId !== null} onClick={() => handleRefreshDynamic(item)}
                            title="Refresh" className="gallery-action disabled:opacity-50">
                            <RefreshCw className="size-4" />
                          </button>
                        )}
                        <button type="button" onClick={() => handleDelete(item)} title="Delete" className="gallery-action hover:text-red-600">
                          <Trash2 className="size-4" />
                        </button>
                      </div>
                    </div>
                    {item.tags.length > 0 && (
                      <div className="truncate text-xs text-stone-500" title={item.tags.join(', ')}>
                        {item.tags.slice(0, 4).map((tag, index) => <span key={tag}>{index > 0 && ' · '}<span>{tag}</span></span>)}
                      </div>
                    )}
                  </article>
                ))}
              </div>
              {pager.last > 1 && <div className="mt-5">
                <ContentPager pager={pager} onNavigate={() => gridStart.current?.scrollIntoView()} />
              </div>}
            </>
          )}
        </section>
      </div>
    </div>
  )
}
