export interface AuthStatus {
  auth_mode: 'session' | 'basic' | 'disabled'
  setup_required: boolean
  authenticated: boolean
  username: string | null
}

export interface LastSentPreview {
  id: number
  title: string
  kind: 'photo' | 'webpage' | 'widget'
  thumbnail_url: string
  media_url: string
}

export interface Device {
  managed: boolean
  frame_pending: boolean
  delivery_status: 'queued' | 'refreshing' | 'success' | 'unchanged' | 'error' | null
  maintenance: 'update' | 'reboot' | null
  maintenance_status: 'queued' | 'accepted' | 'success' | 'error' | null
  id: number
  friendly_name: string
  address: string
  color: string
  orientation: 'landscape' | 'portrait'
  display_name: string
  resolution: string
  online: boolean
  node_id: string | null
  hostname: string | null
  node_version: string | null
  has_token: boolean
  capabilities: string[]
  last_seen_at: string | null
  auto_update_enabled: boolean
  auto_update_kind: 'app' | 'os' | 'both'
  auto_update_day: 'daily' | 'mon' | 'tue' | 'wed' | 'thu' | 'fri' | 'sat' | 'sun'
  auto_update_time: string
  last_update_at: string | null
  last_update_status: string | null
  last_update_message: string | null
  last_sent_content_id: number | null
  last_sent: LastSentPreview | null
  last_sent_at: string | null
  created_at: string | null
}

export interface DiscoveredNode {
  key: string
  node_id: string | null
  friendly_name: string
  hostname: string | null
  address: string
  display_name: string
  resolution: string
  orientation: 'landscape' | 'portrait'
  node_version: string
  capabilities: string[]
  source: 'mdns' | 'announce' | 'scan' | string
  has_token: boolean
  last_seen_at: string
  adopted: boolean
  device_id: number | null
}

export interface PiIdentity {
  address: string
  fingerprint: string
  algorithm: string
}

export interface NodeMetrics {
  supported: boolean
  cpu_percent?: number | null
  memory_percent?: number | null
  disk_percent?: number | null
  temperature_c?: number | null
  uptime_seconds?: number | null
  load_avg?: number[] | null
  ip_address?: string | null
}

export interface NodeStatusResponse {
  online: boolean
  device: Device
  info: Record<string, unknown> | null
  metrics: NodeMetrics
  error: string | null
}

export type NodeAction = 'clear' | 'test' | 'reboot' | 'update' | 'system_update'

export interface ContentItem {
  id: number
  kind: 'photo' | 'webpage' | 'widget'
  title: string
  filename: string
  source_url: string | null
  widget_type: 'weather' | 'note' | 'rss' | null
  widget_config: Record<string, unknown>
  tags: string[]
  description: string
  favorite: boolean
  width: number | null
  height: number | null
  file_size: number | null
  media_url: string
  thumbnail_url: string
  created_at: string | null
  updated_at: string | null
}

export interface CropConfig {
  id?: number
  content_id: number
  device_id: number | null
  x: number
  y: number
  width: number
  height: number
  fit_mode: 'cover' | 'contain'
  background_color: string
  photo_profile: 'natural' | 'enhanced' | 'vivid'
}

export type PhotoDraft = Omit<CropConfig, 'id' | 'content_id' | 'device_id'>
export type PhotoComparison = { device_id: number } & (
  { method: 'pimoroni' } | { method: 'hub'; crop: PhotoDraft }
)

export interface PlanSlot {
  start: string
  title: string
  thumbnail: string | null
  content_id: number | null
  kind?: 'photo' | 'webpage' | 'widget' | null
  /** Immich album a single photo belongs to. */
  from_album?: string | null
  album: string | null
  photo_ids?: number[] | null
  playlist_all?: boolean
  playlist_tag?: string | null
  playlist_favorites_only?: boolean
  minutes: number | null
  order: 'numeric' | 'shuffle' | null
  error?: string | null
}

export interface DayPlan {
  id: number
  weekdays: number[]
  slots: PlanSlot[]
}

export interface PlanCalendar {
  now: string
  timezone: string
  days: Record<string, number | null>
  plans: Record<number, DayPlan>
}

export interface ScheduleRule {
  id: number
  name: string
  device_id: number
  device_name: string | null
  device_color: string
  content_id: number | null
  content_title: string | null
  content_kind: string | null
  content_thumbnail: string | null
  rule_type: 'once' | 'daily' | 'weekly' | 'monthly' | 'interval' | 'playlist'
  playlist_order?: 'numeric' | 'shuffle' | null
  playlist_content_ids: number[] | null
  time_block: { first_date: string; start: string; end: string; days: number[] } | null
  first_runs?: string[]
  next_run_at: string
  interval_minutes: number | null
  immich_album_id: string | null
  playlist_tag: string | null
  playlist_favorites_only: boolean
  refresh_before_send: boolean
  enabled: boolean
  last_run_at: string | null
  last_status: string | null
  last_message: string | null
}

export type UpcomingRun = Pick<ScheduleRule, 'device_id' | 'name' | 'next_run_at'> & { timezone?: string }

export interface AppSettings {
  browserless_url: string
  browserless_token: string
  ai_enabled: boolean
  ai_model: 'small' | 'medium' | 'large'
  ai_max_tags: number
  ai_min_confidence: number
  default_location: string
  pairing_token?: string
  hub_url?: string
  immich_url: string
  immich_has_api_key: boolean
  immich_download_quality: 'preview' | 'original'
  immich_sync_interval_minutes: number
}

export interface ImmichSubscription {
  id: number
  immich_album_id: string
  name: string
  tag_name: string
  enabled: boolean
  remove_deleted: boolean
  asset_count: number
  last_synced_at: string | null
  last_sync_status: string | null
  last_sync_message: string | null
  created_at: string | null
}

export interface LocalAlbum extends ImmichSubscription {
  cover_url: string | null
}

export interface ImmichRemoteAlbum {
  id: string
  album_name: string
  description: string
  asset_count: number
  thumbnail_asset_id: string | null
  shared: boolean
  updated_at: string | null
  subscribed: boolean
  subscription: ImmichSubscription | null
}

export interface ImmichSyncResult {
  subscription: ImmichSubscription
  imported: number
  skipped: number
  removed: number
  errors: string[]
}

export interface AIModel {
  id: AppSettings['ai_model']
  model_name: string
  description: string
  download_bytes: number
}

export interface AIStatus {
  worker_enabled: boolean
  model_id: AppSettings['ai_model']
  model_state: 'idle' | 'queued' | 'checking' | 'downloading' | 'loading' | 'ready' | 'error'
  model_progress: number
  model_error: string | null
  ai_available: boolean
  queued: number
  active_content_id: number | null
  processed: number
  errors: number
  last_error: string | null
}

export interface SendHistoryRow {
  id: number
  content_id: number | null
  content_title: string | null
  device_id: number
  status: string
  message: string | null
  sent_at: string | null
  completed_at: string | null
  delivery_id: string | null
}

let unauthorizedHandler: (() => void) | null = null

export function setUnauthorizedHandler(handler: (() => void) | null) {
  unauthorizedHandler = handler
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  const data = await res.json().catch(() => ({}))
  if (res.status === 401 && !url.startsWith('/api/v1/auth/')) {
    unauthorizedHandler?.()
  }
  if (!res.ok) {
    throw new Error(data.error || data.message || `Request failed (${res.status})`)
  }
  return data as T
}

export const api = {
  // Auth
  authStatus: () => request<AuthStatus>('/api/v1/auth/status'),
  authSetup: (payload: { username: string; password: string }) =>
    request<AuthStatus>('/api/v1/auth/setup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authLogin: (payload: { username: string; password: string }) =>
    request<AuthStatus>('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authLogout: (everywhere = false) =>
    request<{ authenticated: boolean }>('/api/v1/auth/logout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ everywhere }),
    }),
  updateAccount: (payload: { current_password: string; username?: string; new_password?: string }) =>
    request<AuthStatus>('/api/v1/auth/account', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Devices & Nodes
  listDevices: () => request<{ devices: Device[] }>('/api/v1/devices'),
  piDefaults: () => request<{ hub_url: string; version: string }>('/api/v1/pi/defaults'),
  identifyPi: (host: string) => request<PiIdentity>('/api/v1/pi/identify', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ host }),
  }),
  setupPi: (payload: {
    method: 'command' | 'ssh'
    name: string
    hub_url: string
    host?: string
    username?: string
    password?: string
    fingerprint?: string
  }) => request<{ id: string; command?: string }>('/api/v1/pi/setup', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  }),
  setupStatus: (id: string) =>
    request<{ phase: string; name: string; device: Device | null }>(`/api/v1/pi/setup/${id}`),
  revokeSetup: (id: string) => request(`/api/v1/pi/setup/${id}`, { method: 'DELETE' }),
  discoverNodes: (params?: { scan?: boolean; subnet?: string; port?: number }) => {
    const qs = new URLSearchParams()
    if (params?.scan) qs.set('scan', 'true')
    if (params?.subnet) qs.set('subnet', params.subnet)
    if (params?.port) qs.set('port', String(params.port))
    const query = qs.toString()
    return request<{ nodes: DiscoveredNode[]; error?: string }>(
      `/api/v1/devices/discover${query ? `?${query}` : ''}`,
    )
  },
  adoptNode: (payload: {
    key?: string
    address?: string
    friendly_name?: string
    color?: string
    orientation?: 'landscape' | 'portrait'
    api_token?: string
  }) =>
    request<{ device: Device; already_adopted?: boolean }>('/api/v1/devices/adopt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  probeDevice: (address: string, apiToken?: string) => {
    const qs = new URLSearchParams({ address })
    if (apiToken) qs.set('api_token', apiToken)
    return request<{
      online: boolean
      info?: {
        display_name: string
        resolution: string
        orientation?: 'landscape' | 'portrait'
        node_id?: string | null
        hostname?: string | null
        node_version?: string | null
        capabilities?: string[]
      }
    }>(`/api/v1/devices/probe?${qs.toString()}`)
  },
  createDevice: (payload: Partial<Device> & { api_token?: string }) =>
    request<{ device: Device }>('/api/v1/devices', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateDevice: (
    id: number,
    payload: Partial<Device> & { sync_remote?: boolean; api_token?: string },
  ) =>
    request<{ device: Device }>(`/api/v1/devices/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteDevice: (id: number) =>
    request<{ deleted: boolean }>(`/api/v1/devices/${id}`, { method: 'DELETE' }),
  testDevice: (id: number) =>
    request<{ online: boolean; device: Device }>(`/api/v1/devices/${id}/test`, { method: 'POST' }),
  deviceHistory: (id: number) =>
    request<{ history: SendHistoryRow[] }>(`/api/v1/devices/${id}/history`),
  getNodeStatus: (id: number) => request<NodeStatusResponse>(`/api/v1/devices/${id}/status`),
  getNodePreviewUrl: (id: number, cacheBust: number) =>
    `/api/v1/devices/${id}/preview?t=${cacheBust}`,
  runNodeAction: (id: number, action: NodeAction, payload?: Record<string, unknown>) =>
    request<{ ok: boolean; action: string; result: Record<string, unknown> }>(
      `/api/v1/devices/${id}/actions/${action}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload ?? {}),
      },
    ),
  getNodeLogs: (id: number, lines = 100) =>
    request<{ supported: boolean; lines: string[] }>(`/api/v1/devices/${id}/logs?lines=${lines}`),
  uploadDirectToNode: (id: number, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<{ status: string; device: Device }>(`/api/v1/devices/${id}/upload`, {
      method: 'POST',
      body: form,
    })
  },

  // Content
  previewComparison: async (id: number, version: PhotoComparison, signal: AbortSignal) => {
    const response = await fetch(`/api/v1/content/${id}/compare/preview`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(version), signal,
    })
    const digest = response.headers.get('X-Frame-SHA256')
    if (!response.ok || !digest) throw new Error('Could not prepare the comparison. Reopen this photo to retry.')
    return { blob: await response.blob(), digest }
  },
  sendComparison: (id: number, version: PhotoComparison, digest: string) =>
    request<{ history: SendHistoryRow }>(`/api/v1/content/${id}/compare/send`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...version, digest }),
    }),

  previewUrl: (id: number, device: Device, version: number) =>
    `/api/v1/content/${id}/preview?device_id=${device.id}&v=${version}-${encodeURIComponent(device.resolution)}-${device.orientation}-${device.capabilities.includes('ac073tc1a-png-v1') ? 'ink' : 'rgb'}`,
  previewCrop: async (id: number, deviceId: number, body: string, signal: AbortSignal) => {
    const response = await fetch(`/api/v1/content/${id}/preview?device_id=${deviceId}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal,
    })
    if (!response.ok) throw new Error('Could not render the ink preview.')
    return response.blob()
  },
  getContent: (id: number) => request<{ item: ContentItem }>(`/api/v1/content/${id}`),
  listContent: (params: { kind: string; q: string; favorite: boolean; album: string;
      page: number; perPage: number }, signal: AbortSignal) => {
    const qs = new URLSearchParams({ page: String(params.page), per_page: String(params.perPage) })
    if (params.kind !== 'all') qs.set('kind', params.kind)
    if (params.q) qs.set('q', params.q)
    if (params.favorite) qs.set('favorite', 'true')
    if (params.album) qs.set('album', params.album)
    return request<{ items: ContentItem[]; total: number }>(`/api/v1/content?${qs}`, { signal })
  },
  uploadPhotos: (files: FileList | File[]) => {
    const form = new FormData()
    Array.from(files).forEach((f) => form.append('file', f))
    return request<{ items: ContentItem[]; errors: string[] }>('/api/v1/content/upload', {
      method: 'POST',
      body: form,
    })
  },
  createWebpage: (payload: { title: string; url: string }) =>
    request<{ item: ContentItem }>('/api/v1/content/webpage', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  createWidget: (payload: {
    widget_type: 'weather' | 'note' | 'rss'
    title: string
    widget_config: Record<string, unknown>
  }) =>
    request<{ item: ContentItem }>('/api/v1/content/widget', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateContent: (id: number, payload: Partial<ContentItem>) =>
    request<{ item: ContentItem }>(`/api/v1/content/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteContent: (id: number) =>
    request<{ deleted: boolean }>(`/api/v1/content/${id}`, { method: 'DELETE' }),
  refreshContent: (id: number) =>
    request<{ item: ContentItem }>(`/api/v1/content/${id}/refresh`, { method: 'POST' }),
  tagContent: (id: number) =>
    request<{ item: ContentItem; tags: string[]; queued?: boolean }>(`/api/v1/content/${id}/tag`, { method: 'POST' }),
  getCrop: (contentId: number, deviceId?: number) =>
    request<{ crop: CropConfig | null }>(
      `/api/v1/content/${contentId}/crop${deviceId ? `?device_id=${deviceId}` : ''}`,
    ),
  saveCrop: (contentId: number, payload: Omit<CropConfig, 'id' | 'content_id'>) =>
    request<{ crop: CropConfig }>(`/api/v1/content/${contentId}/crop`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  sendContent: (contentId: number, deviceId: number, refresh = false) =>
    request<{ status: string; device: Device }>(`/api/v1/content/${contentId}/send`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ device_id: deviceId, refresh }),
    }),

  // Schedules
  calendar: (device: number, date: string) =>
    request<PlanCalendar>(`/api/v1/schedules/plan/${device}` + (date ? `?date=${date}` : '')),
  saveDay: (device: number, changes: {
    date: string; previous: number | null; slots?: PlanSlot[]; weekdays?: number[]; restore?: boolean; swap?: string[]
  }) => request<{ saved: boolean; plan_id: number | null }>(`/api/v1/schedules/plan/${device}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(changes),
  }),
  listSchedules: () => request<{ schedules: ScheduleRule[]; timezone?: string }>('/api/v1/schedules'),
  upcomingRuns: () => request<{ runs: UpcomingRun[]; timezone?: string }>('/api/v1/schedules/upcoming'),
  createSchedule: (payload: Record<string, unknown>) =>
    request<{ schedule: ScheduleRule }>('/api/v1/schedules', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateSchedule: (id: number, payload: Record<string, unknown>) =>
    request<{ schedule: ScheduleRule }>(`/api/v1/schedules/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteSchedule: (id: number) =>
    request<{ deleted: boolean }>(`/api/v1/schedules/${id}`, { method: 'DELETE' }),
  runSchedule: (id: number) =>
    request<{ status: string; message: string; schedule: ScheduleRule }>(`/api/v1/schedules/${id}/run`, {
      method: 'POST',
    }),
  skipSchedule: (id: number) =>
    request<{ schedule: ScheduleRule }>(`/api/v1/schedules/${id}/skip`, { method: 'POST' }),

  // Settings
  getSettings: () =>
    request<{ settings: AppSettings; ai_status: AIStatus; ai_models: AIModel[] }>('/api/v1/settings'),
  getAIStatus: () => request<{ ai_status: AIStatus }>('/api/v1/settings/ai/status'),
  updateSettings: (payload: Partial<AppSettings> & { immich_api_key?: string }) =>
    request<{ settings: AppSettings; ai_status: AIStatus }>('/api/v1/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  retagAll: () =>
    request<{ queued: number; ai_status: AIStatus }>('/api/v1/settings/ai/retag-all', {
      method: 'POST',
    }),

  // Immich
  testImmich: (payload?: { immich_url?: string; immich_api_key?: string }) =>
    request<{ ok: boolean; album_count: number; message: string }>('/api/v1/immich/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload ?? {}),
    }),
  listImmichAlbums: () => request<{ albums: ImmichRemoteAlbum[] }>('/api/v1/immich/albums'),
  listImmichSubscriptions: () =>
    request<{ subscriptions: LocalAlbum[] }>('/api/v1/immich/subscriptions?summary=1'),
  subscribeImmichAlbum: (payload: {
    immich_album_id: string
    remove_deleted?: boolean
    sync_now?: boolean
  }) =>
    request<ImmichSyncResult>('/api/v1/immich/subscriptions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateImmichSubscription: (
    id: number,
    payload: { enabled?: boolean; remove_deleted?: boolean },
  ) =>
    request<{ subscription: ImmichSubscription }>(`/api/v1/immich/subscriptions/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  syncImmichSubscription: (id: number) =>
    request<ImmichSyncResult>(`/api/v1/immich/subscriptions/${id}/sync`, { method: 'POST' }),
  syncAllImmich: () =>
    request<{
      synced: number
      imported: number
      skipped: number
      removed: number
      errors: string[]
    }>('/api/v1/immich/sync-all', { method: 'POST' }),
  unsubscribeImmichAlbum: (id: number, deletePhotos = false) =>
    request<{ deleted: boolean }>(
      `/api/v1/immich/subscriptions/${id}${deletePhotos ? '?delete_photos=true' : ''}`,
      { method: 'DELETE' },
    ),
}
