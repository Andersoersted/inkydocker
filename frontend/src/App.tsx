import { useEffect, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { CalendarDays, Images, Monitor, Settings2 } from 'lucide-react'
import { api, type ContentItem, type LocalAlbum } from './api/client'
import { useDashboardEvents } from './api/events'
import { AddContentModal } from './components/AddContentModal'
import { CropStudioModal } from './components/CropStudioModal'
import { ScheduleModal } from './components/ScheduleModal'
import { DisplaysPage } from './pages/DisplaysPage'
import { LibraryPage } from './pages/LibraryPage'
import { SchedulePage } from './pages/SchedulePage'
import { SettingsPage } from './pages/SettingsPage'

type Page = 'library' | 'schedule' | 'displays' | 'settings'
type ScheduleTarget = { deviceId?: number; item?: ContentItem }

export default function App() {
  const queryClient = useQueryClient()
  const live = useDashboardEvents()
  const [{ page, deviceId }, setRoute] = useState<{ page: Page; deviceId?: number }>({
    page: window.location.hash === '#schedule' ? 'schedule' : 'library',
  })
  const [selectedDeviceId, setSelectedDeviceId] = useState<number | null>(null)

  const [showAddModal, setShowAddModal] = useState(false)
  const [cropItem, setCropItem] = useState<ContentItem | null>(null)
  const [scheduleTarget, setScheduleTarget] = useState<ScheduleTarget>()
  const [planAlbum, setPlanAlbum] = useState<LocalAlbum>()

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
    queryFn: () => api.listSchedules().then((r) => r.schedules),
    enabled: page === 'schedule',
  })

  const devices = devicesQuery.data ?? []
  const schedules = schedulesQuery.data ?? []
  const activeDeviceId = devices.some(d => d.id === selectedDeviceId) ? selectedDeviceId : devices[0]?.id ?? null

  function navigate(page: Page, deviceId?: number) {
    if (page !== 'schedule') setPlanAlbum(undefined)
    if (page === 'library' && deviceId) setSelectedDeviceId(deviceId)
    setRoute({ page, deviceId })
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
        {page === 'library' && (
          <LibraryPage
            key={deviceId ?? 'all'}
            startInRoom={!!deviceId}
            devices={devices}
            selectedDeviceId={activeDeviceId}
            onSelectDevice={setSelectedDeviceId}
            onOpenAdd={() => setShowAddModal(true)}
            onOpenCrop={(item) => setCropItem(item)}
            onRotateAlbum={album => {
              setPlanAlbum(album)
              navigate('schedule', activeDeviceId ?? undefined)
            }}
            onGoToDisplays={() => navigate('displays')}
            onGoToSchedule={id => navigate('schedule', id)}
            onRefreshAll={() => invalidate('immich-subscriptions', 'content', 'ai-status')}
          />
        )}
        {page === 'schedule' && (
          <SchedulePage
            key={deviceId ?? 'all'}
            devices={devices}
            initialDeviceId={deviceId ?? activeDeviceId ?? undefined}
            initialAlbum={planAlbum}
            onAlbumHandled={() => setPlanAlbum(undefined)}
            onOpenAdd={() => setShowAddModal(true)}
            schedules={schedules}
            onOpenNew={id => setScheduleTarget({ deviceId: id })}
            onChanged={() => invalidate('schedules', 'devices')}
          />
        )}
        {page === 'displays' && (
          <DisplaysPage devices={devices} onChanged={() => invalidate('devices')}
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
          initialDeviceId={activeDeviceId}
          onClose={() => setCropItem(null)}
          onUpdated={savedDeviceId => {
            if (savedDeviceId) setSelectedDeviceId(savedDeviceId)
            invalidate('content', 'devices', 'ai-status')
          }}
          onSchedule={(item, deviceId) => setScheduleTarget({ item, deviceId })}
        />
      )}

      {scheduleTarget !== undefined && (
        <ScheduleModal
          devices={devices}
          preselectedItem={scheduleTarget.item}
          preselectedDeviceId={scheduleTarget.deviceId ?? activeDeviceId}
          onClose={() => setScheduleTarget(undefined)}
          onCreated={() => invalidate('schedules')}
        />
      )}
    </div>
  )
}
