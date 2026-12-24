import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  api,
  setUnauthorizedHandler,
  type AuthStatus,
  type ContentItem,
  type LocalAlbum,
} from './api/client'
import { useDashboardEvents } from './api/events'
import { AddContentModal } from './components/AddContentModal'
import { AuthGate } from './components/AuthGate'
import { BrandLogo } from './components/BrandLogo'
import { CropStudioModal } from './components/CropStudioModal'
import { Notice, useFeedback } from './components/Feedback'
import { ScheduleModal } from './components/ScheduleModal'
import { DisplaysPage } from './pages/DisplaysPage'
import { LibraryPage } from './pages/LibraryPage'
import { SchedulePage } from './pages/SchedulePage'
import { SettingsPage } from './pages/SettingsPage'

type Page = 'library' | 'schedule' | 'displays' | 'settings'
export type ScheduleTarget = { item?: ContentItem; album?: LocalAlbum; photos?: ContentItem[]; start?: string }

export default function App() {
  const queryClient = useQueryClient()
  const authQuery = useQuery({
    queryKey: ['auth-status'],
    queryFn: api.authStatus,
    retry: false,
    staleTime: 60_000,
  })

  useEffect(() => {
    setUnauthorizedHandler(() => {
      queryClient.setQueryData<AuthStatus>(['auth-status'], (prev) => ({
        auth_mode: prev?.auth_mode ?? 'session',
        setup_required: false,
        authenticated: false,
        username: null,
      }))
      queryClient.removeQueries({ predicate: (query) => query.queryKey[0] !== 'auth-status' })
    })
    return () => setUnauthorizedHandler(null)
  }, [queryClient])

  function handleAuthChange(next: AuthStatus) {
    queryClient.setQueryData(['auth-status'], next)
  }

  function handleSignedOut() {
    queryClient.setQueryData<AuthStatus>(['auth-status'], {
      auth_mode: 'session',
      setup_required: false,
      authenticated: false,
      username: null,
    })
    queryClient.removeQueries({ predicate: (query) => query.queryKey[0] !== 'auth-status' })
  }

  if (authQuery.isPending) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-stone-50 px-4 text-sm text-stone-500">
        Loading InkyDocker…
      </div>
    )
  }

  if (authQuery.isError) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-stone-50 px-4">
        <div className="w-full max-w-md">
          <Notice error retry={() => authQuery.refetch()}>
            Could not connect to InkyDocker. {(authQuery.error as Error).message}
          </Notice>
        </div>
      </div>
    )
  }

  if (!authQuery.data.authenticated) {
    return <AuthGate status={authQuery.data} onAuthenticated={handleAuthChange} />
  }

  return (
    <AuthenticatedApp
      auth={authQuery.data}
      onAuthChange={handleAuthChange}
      onSignedOut={handleSignedOut}
    />
  )
}

function AuthenticatedApp({
  auth,
  onAuthChange,
  onSignedOut,
}: {
  auth: AuthStatus
  onAuthChange: (next: AuthStatus) => void
  onSignedOut: () => void
}) {
  const queryClient = useQueryClient()
  const live = useDashboardEvents(true)
  const scheduleFeedback = useFeedback()
  const [page, setPage] = useState<Page>(window.location.hash === '#schedule' ? 'schedule' : 'library')
  const [startAtTop, setStartAtTop] = useState(false)
  const libraryPosition = useRef({ search: '', kind: 'all', favorite: false, album: '', page: 1, scroll: 0 })
  const [selectedDeviceId, setSelectedDeviceId] = useState<number | null>(null)
  const [signingOut, setSigningOut] = useState(false)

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
    setStartAtTop(next === 'library' && !!deviceId)
    setPlanTarget(target)
    setPage(next)
    window.scrollTo(0, 0)
  }

  function invalidate(...topics: string[]) {
    for (const topic of topics) void queryClient.invalidateQueries({ queryKey: [topic] })
  }

  async function handleSignOut() {
    setSigningOut(true)
    try {
      await api.authLogout(false)
    } finally {
      setSigningOut(false)
      onSignedOut()
    }
  }

  const notices = <>
    {devicesQuery.isPending && <p role="status" className="mb-4 text-stone-600">Loading displays…</p>}
    {devicesQuery.isError && <div className="mb-4"><Notice error retry={() => devicesQuery.refetch()}>Could not load displays.</Notice></div>}
    {missing && <div role="alert" className="mb-4 flex flex-wrap items-center gap-3 text-amber-800">
      The selected display is no longer available.
      {!!devices.length && <select aria-label="Choose another display" className="control" value=""
        onChange={event => setSelectedDeviceId(Number(event.target.value))}>
        <option disabled value="">Choose another display</option>
        {devices.map(d => <option value={d.id} key={d.id}>{d.friendly_name}</option>)}
      </select>}
    </div>}
  </>

  return (
    <div className="relative min-h-screen bg-stone-50">
      <header className="hub-header">
        <BrandLogo onClick={() => navigate('library')} />
        <nav aria-label="Hub">
          {([['library', 'Library'], ['schedule', 'Schedule'], ['displays', 'Displays'], ['settings', 'Settings']] as const)
            .map(([key, label]) => (
              <button key={key} type="button" aria-current={page === key ? 'page' : undefined}
                onClick={() => navigate(key)}>{label}</button>
            ))}
          {auth.auth_mode === 'session' && (
            <button
              type="button"
              onClick={handleSignOut}
              disabled={signingOut}
              title={auth.username ? `Sign out (${auth.username})` : 'Sign out'}
              aria-label="Sign out"
            >
              Sign out
            </button>
          )}
        </nav>
      </header>

      {page === 'library' && (
        <LibraryPage
          notices={notices}
          displaysLoaded={devicesQuery.isSuccess}
          position={libraryPosition}
          startAtTop={startAtTop}
          devices={devices}
          selectedDeviceId={activeDeviceId}
          onSelectDevice={setSelectedDeviceId}
          onOpenAdd={() => setShowAddModal(true)}
          onOpenCrop={(item) => setCropItem(item)}
          onRotateAlbum={album => navigate('schedule', activeDeviceId ?? undefined, { album })}
          onSchedulePhotos={photos => navigate('schedule', activeDeviceId ?? undefined,
            photos.length === 1 ? { item: photos[0] } : { photos })}
          onGoToDisplays={() => navigate('displays')}
          onGoToSchedule={(id, item) => navigate('schedule', id, item && { item })}
          onRefreshAll={() => invalidate('immich-subscriptions', 'content', 'ai-status')}
        />
      )}
      {page === 'schedule' && scheduleFeedback.toast}
      {page === 'schedule' && (
        <SchedulePage
          notices={notices}
          devices={devices}
          displaysLoaded={devicesQuery.isSuccess}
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
      {(page === 'displays' || page === 'settings') && <>
        <div className="band" />
        <main className="page">
          {page === 'displays' && notices}
          {page === 'displays' && devicesQuery.data && (
            <DisplaysPage devices={devices} onSelectDisplay={setSelectedDeviceId} onChanged={() => invalidate('devices')}
              onChooseContent={id => navigate('library', id)}
              onViewSchedule={id => navigate('schedule', id)} />
          )}
          {page === 'settings' && (
            <SettingsPage
              aiStatus={aiStatus}
              auth={auth}
              onAuthChange={onAuthChange}
              onSignedOut={onSignedOut}
            />
          )}
        </main>
      </>}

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
