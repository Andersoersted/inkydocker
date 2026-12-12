import { useEffect, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Calendar, Image as ImageIcon, Monitor, Settings } from 'lucide-react'
import { api, type ContentItem, type LocalAlbum } from './api/client'
import { AddContentModal } from './components/AddContentModal'
import { CropStudioModal } from './components/CropStudioModal'
import { ScheduleModal } from './components/ScheduleModal'
import { DisplaysPage } from './pages/DisplaysPage'
import { LibraryPage } from './pages/LibraryPage'
import { SchedulePage } from './pages/SchedulePage'
import { SettingsPage } from './pages/SettingsPage'

type Page = 'library' | 'schedule' | 'displays' | 'settings'

export default function App() {
  const queryClient = useQueryClient()
  const [page, setPage] = useState<Page>('library')
  const [selectedDeviceId, setSelectedDeviceId] = useState<number | null>(null)

  const [showAddModal, setShowAddModal] = useState(false)
  const [cropItem, setCropItem] = useState<ContentItem | null>(null)
  const [scheduleTarget, setScheduleTarget] = useState<ContentItem | LocalAlbum | null | undefined>(undefined)

  const devicesQuery = useQuery({
    queryKey: ['devices'],
    queryFn: () => api.listDevices().then((r) => r.devices),
    refetchInterval: 30_000,
  })
  const contentQuery = useQuery({
    queryKey: ['content'],
    queryFn: async () => {
      const first = await api.listContent({ page: 1 })
      const photos = new Map(first.items.map(item => [item.id, item]))
      for (let page = 2; page <= Math.ceil(first.total / 100); page++) {
        const response = await api.listContent({ page })
        response.items.forEach(item => photos.set(item.id, item))
      }
      return [...photos.values()]
    },
    refetchInterval: page === 'library' ? 60_000 : false,
    enabled: page === 'library' || scheduleTarget !== undefined,
  })
  const { data: aiStatus } = useQuery({
    queryKey: ['ai-status'],
    queryFn: () => api.getAIStatus().then((r) => r.ai_status),
    enabled: page === 'settings' || page === 'library',
    refetchInterval: ({ state: { data } }) => {
      if (!data?.ai_available || !data.worker_enabled) return false
      if (data.model_state === 'error') return 15000
      return data.queued || data.active_content_id ||
        ['queued', 'checking', 'downloading', 'loading'].includes(data.model_state)
        ? 1500 : 15000
    },
  })
  // Background tags can arrive well after the upload response.
  useEffect(() => {
    if (aiStatus?.processed) queryClient.invalidateQueries({ queryKey: ['content'] })
  }, [aiStatus?.processed, queryClient])
  const schedulesQuery = useQuery({
    queryKey: ['schedules'],
    queryFn: () => api.listSchedules().then((r) => r.schedules),
    refetchInterval: page === 'schedule' ? 30_000 : false,
  })

  const devices = devicesQuery.data ?? []
  const items = contentQuery.data ?? []
  const schedules = schedulesQuery.data ?? []
  const activeDeviceId = selectedDeviceId ?? devices[0]?.id ?? null

  function invalidateAll() {
    queryClient.invalidateQueries({ queryKey: ['immich-subscriptions'] })
    queryClient.invalidateQueries({ queryKey: ['ai-status'] })
    queryClient.invalidateQueries({ queryKey: ['devices'] })
    queryClient.invalidateQueries({ queryKey: ['content'] })
    queryClient.invalidateQueries({ queryKey: ['schedules'] })
  }

  return (
    <div className="min-h-screen bg-stone-50">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-stone-200 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-stone-900 text-xs font-bold text-white">
              ID
            </div>
            <span className="text-base font-semibold tracking-tight text-stone-900">
              InkyDocker
            </span>
          </div>

          <nav className="flex items-center gap-1">
            {(
              [
                ['library', 'Library', ImageIcon],
                ['schedule', 'Schedule', Calendar],
                ['displays', 'Displays', Monitor],
                ['settings', 'Settings', Settings],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                aria-label={label}
                type="button"
                onClick={() => setPage(key)}
                className={`flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium transition ${
                  page === key
                    ? 'bg-stone-900 text-white'
                    : 'text-stone-600 hover:bg-stone-100 hover:text-stone-900'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {page === 'library' && (
          <LibraryPage
            devices={devices}
            items={items}
            selectedDeviceId={activeDeviceId}
            onSelectDevice={setSelectedDeviceId}
            onOpenAdd={() => setShowAddModal(true)}
            onOpenCrop={(item) => setCropItem(item)}
            onRotateAlbum={setScheduleTarget}
            onGoToDisplays={() => setPage('displays')}
            onRefreshAll={invalidateAll}
          />
        )}
        {page === 'schedule' && (
          <SchedulePage
            schedules={schedules}
            onOpenNew={() => setScheduleTarget(null)}
            onChanged={invalidateAll}
          />
        )}
        {page === 'displays' && (
          <DisplaysPage devices={devices} onChanged={invalidateAll} />
        )}
        {page === 'settings' && <SettingsPage aiStatus={aiStatus} />}
      </main>

      {/* Modals */}
      {showAddModal && (
        <AddContentModal
          onClose={() => setShowAddModal(false)}
          onCreated={invalidateAll}
        />
      )}

      {cropItem && (
        <CropStudioModal
          item={items.find((item) => item.id === cropItem.id) ?? cropItem}
          devices={devices}
          initialDeviceId={activeDeviceId}
          onClose={() => setCropItem(null)}
          onUpdated={invalidateAll}
          onSchedule={(item, deviceId) => {
            setSelectedDeviceId(deviceId)
            setScheduleTarget(item)
          }}
        />
      )}

      {scheduleTarget !== undefined && (
        <ScheduleModal
          devices={devices}
          items={items}
          preselectedItem={scheduleTarget && 'kind' in scheduleTarget ? scheduleTarget : null}
          preselectedAlbum={scheduleTarget && 'immich_album_id' in scheduleTarget ? scheduleTarget : undefined}
          preselectedDeviceId={activeDeviceId}
          onClose={() => setScheduleTarget(undefined)}
          onCreated={() => {
            invalidateAll()
            if (scheduleTarget && 'immich_album_id' in scheduleTarget) setPage('schedule')
          }}
        />
      )}
    </div>
  )
}
