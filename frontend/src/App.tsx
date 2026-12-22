import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { CalendarDays, Images, Monitor, Settings2 } from 'lucide-react'
import { api, type ContentItem, type LocalAlbum } from './api/client'
import { useDashboardEvents } from './api/events'
import { AddContentModal } from './components/AddContentModal'
import { CropStudioModal } from './components/CropStudioModal'
import { Notice, useFeedback } from './components/Feedback'
import { ScheduleModal } from './components/ScheduleModal'
import { DisplaysPage } from './pages/DisplaysPage'
import { LibraryPage } from './pages/LibraryPage'
import { SchedulePage } from './pages/SchedulePage'
import { SettingsPage } from './pages/SettingsPage'

type Page = 'library' | 'schedule' | 'displays' | 'settings'
export type ScheduleTarget = { item?: ContentItem; album?: LocalAlbum; start?: string }

export default function App() {
  const queryClient = useQueryClient()
  const live = useDashboardEvents()
  const scheduleFeedback = useFeedback()
  const [page, setPage] = useState<Page>(window.location.hash === '#schedule' ? 'schedule' : 'library')
  const [startInRoom, setStartInRoom] = useState(false)
  const libraryPosition = useRef({ search: '', kind: 'all', favorite: false, album: '', page: 1, scroll: 0 })
  const [selectedDeviceId, setSelectedDeviceId] = useState<number | null>(null)

  const [showAddModal, setShowAddModal] = useState(false)
  const [cropItem, setCropItem] = useState<ContentItem | null>(null)
  const [scheduleTarget, setScheduleTarget] = useState<ScheduleTarget>()
  const [planTarget, setPlanTarget] = useState<ScheduleTarget>()

  const devicesQuery = useQuery({
    queryKey: ['devices'],
    queryFn: () => api.listDevices().then((r) => r.devices),
  })
  const cropQuery = useQuery({
    queryKey: ['content', 'item', cropItem?.id],
    queryFn: () => api.getContent(cropItem!.id).then(r => r.item),
    enabled: !!cropItem,
    retry: false,
  })
  const { data: aiStatus } = useQuery({
    queryKey: ['ai-status'],
    queryFn: () => api.getAIStatus().then((r) => r.ai_status),
    enabled: page === 'settings' || page === 'library',
    refetchInterval: ({ state: { data } }) => {
      if (!data?.ai_available || !data.worker_enabled) return false
      return data.queued || data.active_content_id ||
        ['queued', 'checking', 'downloading', 'loading'].includes(data.model_state)
        ? 1500 : false
    },
  })
  // Background tags can arrive well after the upload response.
  useEffect(() => {
    if (!live && aiStatus?.processed) queryClient.invalidateQueries({ queryKey: ['content'] })
  }, [live, aiStatus?.processed, queryClient])
  const schedulesQuery = useQuery({
    queryKey: ['schedules'],
    queryFn: api.listSchedules,
    enabled: page === 'schedule',
  })

  const devices = devicesQuery.data ?? []
  // Only default on first use. A disappearing selection must never silently retarget a send.
  const activeDeviceId = selectedDeviceId ?? devices[0]?.id ?? null
  const missing = activeDeviceId !== null && devicesQuery.isSuccess && !devices.some(d => d.id === activeDeviceId)
  useEffect(() => {
    if (selectedDeviceId === null && activeDeviceId !== null) setSelectedDeviceId(activeDeviceId)
  }, [activeDeviceId, selectedDeviceId])

  function navigate(next: Page, deviceId?: number, target?: ScheduleTarget) {
    scheduleFeedback.clear()
    if (deviceId) setSelectedDeviceId(deviceId)
    setStartInRoom(next === 'library' && !!deviceId)
    setPlanTarget(target)
    setPage(next)
    window.scrollTo(0, 0)
  }

  function invalidate(...topics: string[]) {
    for (const topic of topics) void queryClient.invalidateQueries({ queryKey: [topic] })
  }

  return (
    <div className="min-h-screen bg-stone-50">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-stone-200 bg-surface">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-2 py-2 sm:flex-row sm:px-6 sm:py-3.5">
          <div className="flex items-center gap-2.5 text-xl font-bold tracking-[-.055em]">
            <span className="ink-logo" aria-hidden="true"><i /><i /><i /></span>
            InkyDocker
          </div>

          <nav aria-label="Hub" className="flex w-full items-center gap-1 sm:w-auto">
            {(
              [
                ['library', 'Library', Images],
                ['schedule', 'Schedule', CalendarDays],
                ['displays', 'Displays', Monitor],
                ['settings', 'Settings', Settings2],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                aria-label={label}
                type="button"
                aria-current={page === key ? 'page' : undefined}
                onClick={() => navigate(key)}
                className="flex min-h-11 flex-1 flex-col items-center justify-center gap-1 rounded-lg py-1.5 text-xs font-semibold text-stone-600 transition hover:text-action aria-[current]:bg-tint aria-[current]:text-action sm:min-h-10 sm:flex-row sm:gap-2 sm:px-3.5 sm:text-sm"
              >
                <Icon className="h-4 w-4" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-3 py-4 sm:px-6 sm:py-7">
        {page !== 'settings' && devicesQuery.isPending &&
          <p role="status" className="mb-4 text-sm text-stone-600">Loading displays…</p>}
        {devicesQuery.isError && <Notice error retry={() => devicesQuery.refetch()}>Could not load displays.</Notice>}
        {missing && <div role="alert" className="mb-4 flex flex-wrap items-center gap-3 text-sm text-amber-800">
          The selected display is no longer available.
          {!!devices.length && <select aria-label="Choose another display" className="control" value=""
            onChange={event => setSelectedDeviceId(Number(event.target.value))}>
            <option disabled value="">Choose another display</option>
            {devices.map(d => <option value={d.id} key={d.id}>{d.friendly_name}</option>)}
          </select>}
        </div>}
        {page === 'library' && (
          <LibraryPage
            displaysLoaded={!!devicesQuery.data}
            position={libraryPosition}
            startInRoom={startInRoom}
            devices={devices}
            selectedDeviceId={activeDeviceId}
            onSelectDevice={setSelectedDeviceId}
            onOpenAdd={() => setShowAddModal(true)}
            onOpenCrop={(item) => setCropItem(item)}
            onRotateAlbum={album => navigate('schedule', activeDeviceId ?? undefined, { album })}
            onGoToDisplays={() => navigate('displays')}
            onGoToSchedule={id => navigate('schedule', id)}
            onRefreshAll={() => invalidate('immich-subscriptions', 'content', 'ai-status')}
          />
        )}
        {page === 'schedule' && scheduleFeedback.toast}
        {page === 'schedule' && devicesQuery.data && (
          <SchedulePage
            devices={devices}
            displayId={activeDeviceId ?? undefined}
            onSelectDisplay={setSelectedDeviceId}
            initialTarget={planTarget}
            onTargetHandled={() => setPlanTarget(undefined)}
            onOpenAdd={() => setShowAddModal(true)}
            schedules={schedulesQuery.data?.schedules ?? []}
            loading={schedulesQuery.isPending}
            zone={schedulesQuery.data?.timezone}
            retry={schedulesQuery.isError ? () => schedulesQuery.refetch() : undefined}
            onOpenNew={setScheduleTarget}
            onChanged={() => invalidate('schedules', 'devices')}
          />
        )}
        {page === 'displays' && devicesQuery.data && (
          <DisplaysPage devices={devices} onSelectDisplay={setSelectedDeviceId} onChanged={() => invalidate('devices')}
            onChooseContent={id => navigate('library', id)}
            onViewSchedule={id => navigate('schedule', id)} />
        )}
        {page === 'settings' && <SettingsPage aiStatus={aiStatus} />}
      </main>

      {/* Modals */}
      {showAddModal && (
        <AddContentModal
          onClose={() => setShowAddModal(false)}
          onCreated={() => invalidate('content', 'ai-status')}
        />
      )}

      {cropItem && (
        <CropStudioModal
          item={cropQuery.data ?? cropItem}
          devices={devices}
          deviceId={activeDeviceId} onSelectDisplay={setSelectedDeviceId}
          onClose={() => setCropItem(null)}
          onUpdated={savedDeviceId => {
            if (savedDeviceId) setSelectedDeviceId(savedDeviceId)
            invalidate('content', 'devices', 'ai-status')
          }}
          onSchedule={(item, id) => navigate('schedule', id, { item })}
        />
      )}

      {scheduleTarget !== undefined && (
        <ScheduleModal
          devices={devices}
          preselectedItem={scheduleTarget.item}
          preselectedAlbum={scheduleTarget.album}
          start={scheduleTarget.start}
          zone={schedulesQuery.data?.timezone}
          deviceId={activeDeviceId}
          onSelectDisplay={setSelectedDeviceId}
          onClose={() => setScheduleTarget(undefined)}
          onCreated={() => {
            invalidate('schedules')
            scheduleFeedback.success('Advanced schedule created')
          }}
        />
      )}
    </div>
  )
}
