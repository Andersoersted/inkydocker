import { useConfirmation } from '../components/Dialog'
import { useFeedback, Notice } from '../components/Feedback'
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  CalendarPlus, Check, CloudSun, Crop, Ellipsis, Globe, Heart, Image as ImageIcon, Plus, RefreshCw, Search, Send, Trash2,
} from 'lucide-react'
import { api, type ContentItem, type Device, type LocalAlbum } from '../api/client'
import { AlbumHeader, AlbumShelf, photoCount, useImmichAlbums } from '../components/ImmichAlbums'
import { DisplayWall, wallColor } from '../components/DisplayWall'
import { PiStatus } from '../components/PiStatus'
import { ContentPager, useContentPage } from '../components/ContentPage'

interface LibraryPageProps {
  position: React.RefObject<{ search: string; kind: string; favorite: boolean; album: string; page: number; scroll: number }>
  startAtTop: boolean
  notices: ReactNode
  displaysLoaded: boolean
  devices: Device[]
  selectedDeviceId: number | null
  onSelectDevice: (id: number) => void
  onRotateAlbum: (album: LocalAlbum) => void
  onOpenAdd: () => void
  onOpenCrop: (item: ContentItem) => void
  onGoToDisplays: () => void
  onGoToSchedule: (id: number, item?: ContentItem) => void
  onSchedulePhotos: (photos: ContentItem[]) => void
  onRefreshAll: () => void
}

const kinds = [['all', 'All'], ['photo', 'Photos'], ['widget', 'Smart Widgets'], ['webpage', 'Webpages']] as const
export function LibraryPage({
  position, displaysLoaded, devices, selectedDeviceId, onSelectDevice, onRotateAlbum, onOpenAdd, onOpenCrop, onGoToDisplays,
  onGoToSchedule, onSchedulePhotos, onRefreshAll, startAtTop, notices,
}: LibraryPageProps) {
  const [kindFilter, setKindFilter] = useState(kinds.find(([kind]) => kind === position.current.kind)?.[0] ?? 'all')
  const [favOnly, setFavOnly] = useState(position.current.favorite)
  const [album, setAlbum] = useState(position.current.album)
  const [search, setSearch] = useState(position.current.search)
  const restore = useRef(startAtTop ? 0 : position.current.scroll)
  const { ask, dialog } = useConfirmation()
  const feedback = useFeedback()
  // The photo being tried in the selected frame, and where to return on cancel.
  const [previewId, setPreviewId] = useState<number>()
  const returnTo = useRef<number>(undefined)
  // Photos ticked for one schedule. They may come from several albums and pages.
  const [picked, setPicked] = useState<ContentItem[]>([])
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
    queryKey: ['content', 'item', previewId],
    queryFn: () => api.getContent(previewId!).then(r => r.item),
    enabled: !!activeDevice && !!previewId,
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

  function preview(item: ContentItem) {
    if (!activeDevice) return onOpenCrop(item)
    onSelectDevice(activeDevice.id)
    if (!previewId) returnTo.current = window.scrollY
    setPreviewId(item.id)
    window.scrollTo(0, 0)
  }

  function cancelPreview() {
    setPreviewId(undefined)
    if (returnTo.current !== undefined) window.scrollTo(0, returnTo.current)
    returnTo.current = undefined
  }

  function openAlbum(id: string) {
    setAlbum(id)
    setKindFilter('all')
    setFavOnly(false)
    setSearch('')
    setPreviewId(undefined)
    window.scrollTo(0, 0)
  }

  function togglePicked(item: ContentItem) {
    setPicked(current => current.some(p => p.id === item.id) ? current.filter(p => p.id !== item.id) : [...current, item])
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
      setPreviewId(current => current === item.id ? undefined : current)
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
          setPreviewId(current => current === item.id ? undefined : current)
          setPicked(current => current.filter(p => p.id !== item.id))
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

  if (pi) return <>
    <div className="band" />
    <div className="page" style={wallColor(devices, pi.id)}><PiStatus device={pi} onBack={() => setPiId(undefined)} /></div>
  </>

  return (
    <>
      <DisplayWall devices={devices} selectedDeviceId={selectedDeviceId} runs={runs} compact={!!album} loaded={displaysLoaded}
        preview={previewId && selection.data ? { item: selection.data, version: selection.dataUpdatedAt } : undefined}
        sending={sendingId !== null}
        onSelectDevice={onSelectDevice} onViewPi={viewPi} onGoToDisplays={onGoToDisplays} onSchedule={onGoToSchedule}
        onSend={handleQuickSend} onOpenCrop={onOpenCrop} onCancel={cancelPreview} />
      {dialog}
      {feedback.toast}
      <main className="page">
        {notices}
        <section className="min-w-0" aria-label="Content library">
          {previewId && selection.isError && <div className="mb-4">
            <Notice error retry={() => selection.refetch()}>Could not load this item.</Notice>
          </div>}
          {albumQuery.isError && <div className="mb-4"><Notice error retry={() => albumQuery.refetch()}>Could not load local albums.</Notice></div>}
          {activeAlbum && <AlbumHeader key={activeAlbum.id} album={activeAlbum} albums={albums} onBack={() => openAlbum('')} onSynced={onRefreshAll}
            onRotate={() => activeDevice ? onRotateAlbum(activeAlbum) : feedback.failure('Choose a display first.')} />}
          {album && !activeAlbum && (
            <button type="button" className="mb-4 min-h-11 font-semibold text-action underline" onClick={() => openAlbum('')}>Return to all items</button>
          )}
          <div className="gallery-tools mb-6">
            {!album && <h1 className="text-4xl leading-tight font-bold max-sm:mr-auto">Library</h1>}
            <div role="group" aria-label="Filter" className="underline-tabs -mx-3 flex items-center overflow-x-auto max-sm:order-1 max-sm:w-[calc(100%+1.5rem)] sm:mr-auto">
              {!album && kinds.map(([key, label]) => (
                <button key={key} type="button" aria-pressed={kindFilter === key} onClick={() => setKindFilter(key)}>
                  {key === 'widget' && <span className="max-sm:hidden">Smart </span>}{key === 'widget' ? 'Widgets' : label}
                </button>
              ))}
              <button type="button" aria-pressed={favOnly} onClick={() => setFavOnly(f => !f)}>Favorites</button>
            </div>
            <label className="relative min-w-0 flex-1 basis-52 max-sm:order-2 sm:max-w-60">
              <Search className="pointer-events-none absolute top-1/2 left-4 size-4.5 -translate-y-1/2 text-stone-500" />
              <input type="text" aria-label="Search Library" value={search} onChange={e => setSearch(e.target.value)}
                placeholder="Search titles or AI tags…"
                className="h-11.5 w-full rounded-full bg-surface pr-4 pl-10.5 placeholder:text-stone-500" />
            </label>
            {!album && <button type="button" onClick={onOpenAdd} className="wall-button primary">
              <Plus className="size-4.5" /> Add Content
            </button>}
          </div>
          {!album && kindFilter !== 'widget' && kindFilter !== 'webpage' && !favOnly &&
            <AlbumShelf albums={albums} search={search} onOpen={opened => openAlbum(opened.immich_album_id)} />}
          {picked.length > 0 && (
            <div role="status" className="sticky top-2 z-10 mb-6 flex flex-wrap items-center justify-between gap-x-5 gap-y-2 rounded-[2rem] bg-tint p-2.5 pl-5 shadow-sm">
              <span className="text-lg font-bold">{photoCount(picked.length)} picked</span>
              <span className="flex flex-wrap gap-2">
                <button type="button" className="wall-button" onClick={() => setPicked([])}>Clear</button>
                <button type="button" className="wall-button primary" disabled={!activeDevice} onClick={() => onSchedulePhotos(picked)}>
                  <CalendarPlus className="size-4.5" /> {picked.length === 1 ? 'Schedule this' : 'Schedule these'}</button>
              </span>
            </div>
          )}
          <div ref={gridStart} className="scroll-mt-20" />
          {pending ? (
            <p role="status" className="py-12 text-center text-sm text-stone-500">Loading items…</p>
          ) : error ? (
            <Notice error retry={() => retry()}>Could not load the Library.</Notice>
          ) : album && !items.length && !favOnly && !search ? (
            <div className="rounded-[1.25rem] bg-surface px-4 py-12 text-center text-sm text-stone-600">
              {activeAlbum?.asset_count ? 'No photos match these filters.' : 'Add photos to this album in Immich. They will appear here after sync.'}
            </div>
          ) : !items.length && (search || favOnly || kindFilter !== 'all') ? (
            <div className="rounded-[1.25rem] bg-surface p-8 text-center text-sm">
              <p>No items match these filters.</p>
              <button type="button" className="control mt-3" onClick={() => {
                setSearch('')
                setFavOnly(false)
                setKindFilter('all')
              }}>Clear filters</button>
            </div>
          ) : !items.length ? (
            <div className="flex flex-col items-center rounded-[1.25rem] bg-surface p-8 text-center">
              <ImageIcon className="mb-3 size-10 text-stone-400" />
              <p className="text-sm font-medium text-stone-700">Your Library is empty</p>
              <p className="mt-1 mb-4 text-xs text-stone-500">Upload photos, capture a webpage, or create a live weather/RSS smart widget.</p>
              <button type="button" onClick={onOpenAdd} className="wall-button primary">Add First Item</button>
            </div>
          ) : (
            <>
              <div className="gallery-grid">
                {items.map(item => (
                  <article key={item.id} className="gallery-tile min-w-0" onKeyDown={event => {
                    if (event.key === 'Escape') setMoreId(undefined)
                  }}>
                    <div className="relative">
                      <button type="button" aria-label={'Preview ' + item.title} aria-pressed={previewId === item.id}
                        onClick={() => preview(item)}
                        className="block aspect-5/3 w-full overflow-hidden bg-stone-100 transition hover:ring-2 hover:ring-action aria-pressed:ring-4 aria-pressed:ring-action">
                        <img src={item.thumbnail_url} alt={item.title} loading="lazy" className="size-full object-cover" />
                      </button>
                      {item.kind === 'photo' && (
                        <button type="button" aria-label={'Pick ' + item.title} aria-pressed={picked.some(p => p.id === item.id)}
                          onClick={() => togglePicked(item)} className="group absolute top-0 left-0 grid size-11 place-items-center">
                          <span className="grid size-6.5 place-items-center rounded-full border-2 border-white bg-[#03283048] text-transparent shadow group-hover:bg-[#032830a0] group-aria-pressed:bg-[#0b5563] group-aria-pressed:text-white">
                            <Check className="size-4" strokeWidth={3.4} /></span>
                        </button>
                      )}
                    </div>
                    <div className="gallery-caption relative mt-1.5 flex items-center">
                      <h3 title={item.title} className="mr-auto flex min-w-0 items-center gap-1 text-lg leading-tight font-bold">
                        {item.kind === 'webpage' && <Globe className="size-4 shrink-0 text-stone-500" />}
                        {item.kind === 'widget' && <CloudSun className="size-4 shrink-0 text-stone-500" />}
                        <span className="truncate">{item.title}</span>
                      </h3>
                      <button type="button" onClick={() => handleToggleFavorite(item)} title="Toggle favorite"
                        aria-pressed={item.favorite} className="gallery-action shrink-0">
                        <Heart className={item.favorite ? 'size-5 fill-action text-action' : 'size-5'} />
                      </button>
                      <button type="button" aria-label={'More actions for ' + item.title} aria-expanded={moreId === item.id}
                        onClick={() => setMoreId(moreId === item.id ? undefined : item.id)}
                        className="gallery-action gallery-more aria-expanded:bg-tint aria-expanded:text-action">
                        <Ellipsis className="size-5" />
                      </button>
                      <div className="image-actions absolute right-1 bottom-full mb-2 rounded-full bg-surface/95 shadow-sm transition-opacity"
                        onClick={() => setMoreId(undefined)}>
                        <button type="button" aria-label={sendingId === item.id ? 'Sending…' : activeDevice ? 'Send to ' + activeDevice.friendly_name : 'Send'}
                          title={activeDevice ? 'Send to ' + activeDevice.friendly_name : 'Send'}
                          disabled={sendingId !== null || !activeDevice} onClick={() => handleQuickSend(item)}
                          className="gallery-action disabled:opacity-50">
                          {sendingId === item.id ? <RefreshCw className="size-4 animate-spin" /> : <Send className="size-4" />}
                        </button>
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
                      <div className="truncate text-sm text-stone-500" title={item.tags.join(', ')}>
                        {item.tags.slice(0, 4).map((tag, index) => <span key={tag}>{index > 0 && ' · '}<span>{tag}</span></span>)}
                      </div>
                    )}
                  </article>
                ))}
              </div>
              {pager.last > 1 && <div className="mt-8">
                <ContentPager pager={pager} onNavigate={() => gridStart.current?.scrollIntoView()} />
              </div>}
            </>
          )}
        </section>
      </main>
    </>
  )
}
