export interface LastSentPreview {
  id: number
  title: string
  kind: 'photo' | 'webpage' | 'widget'
  thumbnail_url: string
  media_url: string
}

export interface Device {
  id: number
  friendly_name: string
  address: string
  color: string
  orientation: 'landscape' | 'portrait'
  display_name: string
  resolution: string
  online: boolean
  last_sent_content_id: number | null
  last_sent: LastSentPreview | null
  last_sent_at: string | null
  created_at: string | null
}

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
  next_run_at: string
  interval_minutes: number | null
  playlist_tag: string | null
  playlist_favorites_only: boolean
  refresh_before_send: boolean
  enabled: boolean
  last_run_at: string | null
  last_status: string | null
  last_message: string | null
}

export interface AppSettings {
  browserless_url: string
  browserless_token: string
  ai_enabled: boolean
  ai_model: 'small' | 'medium' | 'large'
  ai_max_tags: number
  ai_min_confidence: number
  default_location: string
}

export interface AIStatus {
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
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.error || data.message || `Request failed (${res.status})`)
  }
  return data as T
}

export const api = {
  // Devices
  listDevices: () => request<{ devices: Device[] }>('/api/v1/devices'),
  probeDevice: (address: string) =>
    request<{ online: boolean; info?: { display_name: string; resolution: string } }>(
      `/api/v1/devices/probe?address=${encodeURIComponent(address)}`,
    ),
  createDevice: (payload: Partial<Device>) =>
    request<{ device: Device }>('/api/v1/devices', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateDevice: (id: number, payload: Partial<Device> & { sync_remote?: boolean }) =>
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

  // Content
  listContent: (params?: { kind?: string; q?: string; favorite?: boolean }) => {
    const qs = new URLSearchParams()
    if (params?.kind && params.kind !== 'all') qs.set('kind', params.kind)
    if (params?.q) qs.set('q', params.q)
    if (params?.favorite) qs.set('favorite', 'true')
    return request<{ items: ContentItem[]; total: number }>(`/api/v1/content?${qs.toString()}`)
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
    request<{ item: ContentItem; tags: string[] }>(`/api/v1/content/${id}/tag`, { method: 'POST' }),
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
  listSchedules: () => request<{ schedules: ScheduleRule[] }>('/api/v1/schedules'),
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
    request<{ status: string; schedule: ScheduleRule }>(`/api/v1/schedules/${id}/run`, {
      method: 'POST',
    }),
  skipSchedule: (id: number) =>
    request<{ schedule: ScheduleRule }>(`/api/v1/schedules/${id}/skip`, { method: 'POST' }),

  // Settings
  getSettings: () => request<{ settings: AppSettings; ai_status: AIStatus }>('/api/v1/settings'),
  updateSettings: (payload: Partial<AppSettings>) =>
    request<{ settings: AppSettings }>('/api/v1/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  retagAll: () =>
    request<{ queued: number; ai_status: AIStatus }>('/api/v1/settings/ai/retag-all', {
      method: 'POST',
    }),
}
