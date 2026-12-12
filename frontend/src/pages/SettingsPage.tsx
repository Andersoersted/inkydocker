import { useEffect, useState } from 'react'
import { Check, Globe, Images, RefreshCw, Sparkles, Tag } from 'lucide-react'
import {
  api,
  type AIStatus,
  type AppSettings,
  type ImmichRemoteAlbum,
  type ImmichSubscription,
} from '../api/client'

export function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings | null>(null)
  const [aiStatus, setAiStatus] = useState<AIStatus | null>(null)
  const [saving, setSaving] = useState(false)
  const [toast, setToast] = useState<string | null>(null)

  // Immich state
  const [immichApiKey, setImmichApiKey] = useState('')
  const [immichAlbums, setImmichAlbums] = useState<ImmichRemoteAlbum[]>([])
  const [subscriptions, setSubscriptions] = useState<ImmichSubscription[]>([])
  const [immichLoading, setImmichLoading] = useState(false)
  const [immichSyncingId, setImmichSyncingId] = useState<string | number | null>(null)
  const [immichSyncingAll, setImmichSyncingAll] = useState(false)
  const [immichNotice, setImmichNotice] = useState<{
    type: 'success' | 'error'
    text: string
  } | null>(null)

  function showToast(msg: string) {
    setToast(msg)
    setTimeout(() => setToast(null), 3000)
  }

  async function loadImmichData(tryRemote = true) {
    try {
      const subRes = await api.listImmichSubscriptions()
      setSubscriptions(subRes.subscriptions)
    } catch {
      // ignore
    }
    if (!tryRemote) return
    setImmichLoading(true)
    try {
      const res = await api.listImmichAlbums()
      setImmichAlbums(res.albums)
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichLoading(false)
    }
  }

  async function load() {
    const res = await api.getSettings()
    setSettings(res.settings)
    setAiStatus(res.ai_status)
    const configured = Boolean(res.settings.immich_url && res.settings.immich_has_api_key)
    await loadImmichData(configured)
  }

  useEffect(() => {
    load()
  }, [])

  if (!settings) {
    return <div className="py-12 text-center text-sm text-stone-500">Loading settings…</div>
  }

  async function handleSave(e: React.FormEvent) {
    e.preventDefault()
    if (!settings) return
    setSaving(true)
    try {
      const payload: Partial<AppSettings> & { immich_api_key?: string } = { ...settings }
      if (immichApiKey.trim()) {
        payload.immich_api_key = immichApiKey.trim()
      }
      const res = await api.updateSettings(payload)
      setSettings(res.settings)
      setImmichApiKey('')
      showToast('Settings saved')
    } finally {
      setSaving(false)
    }
  }

  async function handleRetagAll() {
    const res = await api.retagAll()
    setAiStatus(res.ai_status)
    showToast(`Queued ${res.queued} photo(s) for AI tagging`)
  }

  async function handleImmichConnect() {
    if (!settings) return
    setImmichLoading(true)
    setImmichNotice(null)
    try {
      // Save Immich settings first so thumbnail proxy & subscriptions use the latest URL/key
      const payload: Partial<AppSettings> & { immich_api_key?: string } = {
        immich_url: settings.immich_url,
        immich_download_quality: settings.immich_download_quality,
        immich_sync_interval_minutes: settings.immich_sync_interval_minutes,
      }
      if (immichApiKey.trim()) {
        payload.immich_api_key = immichApiKey.trim()
      }
      const saved = await api.updateSettings(payload)
      setSettings(saved.settings)
      setImmichApiKey('')

      const test = await api.testImmich()
      const albumRes = await api.listImmichAlbums()
      const subRes = await api.listImmichSubscriptions()
      setImmichAlbums(albumRes.albums)
      setSubscriptions(subRes.subscriptions)
      setImmichNotice({ type: 'success', text: test.message })
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichLoading(false)
    }
  }

  async function handleToggleSubscribe(album: ImmichRemoteAlbum) {
    setImmichSyncingId(album.id)
    setImmichNotice(null)
    try {
      if (album.subscribed && album.subscription) {
        await api.unsubscribeImmichAlbum(album.subscription.id, false)
        setImmichNotice({
          type: 'success',
          text: `Unsubscribed from "${album.album_name}" (already-copied photos kept in Library).`,
        })
      } else {
        const res = await api.subscribeImmichAlbum({
          immich_album_id: album.id,
          sync_now: true,
        })
        setImmichNotice({
          type: 'success',
          text: `Subscribed to "${album.album_name}": copied ${res.imported} photo(s)` +
            (res.skipped ? `, ${res.skipped} already in Library` : '') +
            `. Tagged with "${res.subscription.tag_name}".`,
        })
      }
      await loadImmichData(true)
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichSyncingId(null)
    }
  }

  async function handleSyncOne(sub: ImmichSubscription) {
    setImmichSyncingId(sub.id)
    setImmichNotice(null)
    try {
      const res = await api.syncImmichSubscription(sub.id)
      setImmichNotice({
        type: 'success',
        text: `Synced "${sub.name}": ${res.imported} new, ${res.skipped} existing` +
          (res.removed ? `, ${res.removed} removed` : '') + '.',
      })
      await loadImmichData(immichAlbums.length > 0)
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichSyncingId(null)
    }
  }

  async function handleToggleRemoveDeleted(sub: ImmichSubscription, checked: boolean) {
    try {
      await api.updateImmichSubscription(sub.id, { remove_deleted: checked })
      setSubscriptions((prev) =>
        prev.map((s) => (s.id === sub.id ? { ...s, remove_deleted: checked } : s)),
      )
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    }
  }

  async function handleSyncAll() {
    setImmichSyncingAll(true)
    setImmichNotice(null)
    try {
      const res = await api.syncAllImmich()
      setImmichNotice({
        type: 'success',
        text: `Synced ${res.synced} album(s): ${res.imported} new photo(s), ${res.skipped} existing.`,
      })
      await loadImmichData(immichAlbums.length > 0)
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichSyncingAll(false)
    }
  }

  return (
    <form onSubmit={handleSave} className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-stone-900">Settings</h1>
        <p className="text-sm text-stone-500">
          Configure Immich album subscriptions, automatic AI photo tagging, and Browserless webpage capture.
        </p>
      </div>

      {toast && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-700">
          <Check className="h-4 w-4" /> {toast}
        </div>
      )}

      {/* Immich Photo Sync */}
      <div className="rounded-2xl border border-stone-200 bg-white p-6">
        <div className="mb-1 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Images className="h-5 w-5 text-emerald-600" />
            <h2 className="text-base font-semibold text-stone-900">Immich Album Sync</h2>
          </div>
          {subscriptions.length > 0 && (
            <button
              type="button"
              onClick={handleSyncAll}
              disabled={immichSyncingAll}
              className="flex items-center gap-1.5 rounded-lg border border-stone-300 bg-white px-3 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${immichSyncingAll ? 'animate-spin' : ''}`} />
              {immichSyncingAll ? 'Syncing…' : 'Sync All Now'}
            </button>
          )}
        </div>
        <p className="mb-4 text-xs text-stone-500">
          Connect to your Immich server and subscribe to albums. Subscribed photos are automatically copied into your Library, tagged by album, and ready to cycle on your e-ink displays.
        </p>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">
              Immich IP / Server URL
            </label>
            <input
              type="text"
              value={settings.immich_url}
              onChange={(e) => setSettings({ ...settings, immich_url: e.target.value })}
              placeholder="http://192.168.1.10:2283"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">API Key</label>
            <input
              type="password"
              value={immichApiKey}
              onChange={(e) => setImmichApiKey(e.target.value)}
              placeholder={
                settings.immich_has_api_key ? 'Saved — leave blank to keep' : 'Paste Immich API key'
              }
              autoComplete="off"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Image Quality</label>
            <select
              value={settings.immich_download_quality}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  immich_download_quality: e.target.value as 'preview' | 'original',
                })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            >
              <option value="preview">Preview (Recommended — fast JPEG for e-ink)</option>
              <option value="original">Original (Full uncompressed file)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">
              Auto-Sync Interval (minutes)
            </label>
            <input
              type="number"
              min={0}
              value={settings.immich_sync_interval_minutes}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  immich_sync_interval_minutes: Math.max(0, Number(e.target.value) || 0),
                })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-stone-400">
            Required API scopes: <code>album.read</code>, <code>asset.read</code>,{' '}
            <code>asset.view</code>
          </span>
          <button
            type="button"
            onClick={handleImmichConnect}
            disabled={immichLoading}
            className="flex items-center gap-1.5 rounded-xl bg-stone-900 px-4 py-2 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${immichLoading ? 'animate-spin' : ''}`} />
            {immichLoading ? 'Connecting…' : 'Test & Load Albums'}
          </button>
        </div>

        {immichNotice && (
          <div
            className={`mt-4 rounded-xl border px-4 py-2.5 text-xs ${
              immichNotice.type === 'success'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-red-200 bg-red-50 text-red-700'
            }`}
          >
            {immichNotice.text}
          </div>
        )}

        {/* Album subscription list */}
        {immichAlbums.length > 0 && (
          <div className="mt-5 space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wide text-stone-500">
              Immich Albums ({immichAlbums.length})
            </div>
            <div className="max-h-80 space-y-2 overflow-y-auto pr-1">
              {immichAlbums.map((album) => {
                const sub = album.subscription
                const busy = immichSyncingId === album.id || (sub && immichSyncingId === sub.id)
                return (
                  <div
                    key={album.id}
                    className={`rounded-xl border p-3 transition ${
                      album.subscribed
                        ? 'border-emerald-200 bg-emerald-50/40'
                        : 'border-stone-200 bg-stone-50/50'
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      {album.thumbnail_asset_id ? (
                        <img
                          src={`/api/v1/immich/thumbnail/${encodeURIComponent(album.thumbnail_asset_id)}?size=thumbnail`}
                          alt={album.album_name}
                          className="h-12 w-12 shrink-0 rounded-lg object-cover bg-stone-200"
                          loading="lazy"
                        />
                      ) : (
                        <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-stone-200 text-stone-400">
                          <Images className="h-5 w-5" />
                        </div>
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-sm font-medium text-stone-900">
                          {album.album_name}
                        </div>
                        <div className="text-xs text-stone-500">
                          {album.asset_count} item(s)
                          {album.shared ? ' · Shared' : ''}
                          {sub ? ` · ${sub.asset_count} copied` : ''}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        {album.subscribed && sub && (
                          <button
                            type="button"
                            onClick={() => handleSyncOne(sub)}
                            disabled={Boolean(busy)}
                            title="Sync album now"
                            className="rounded-lg border border-stone-300 bg-white p-2 text-stone-600 hover:bg-stone-100 disabled:opacity-50"
                          >
                            <RefreshCw className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleToggleSubscribe(album)}
                          disabled={Boolean(busy)}
                          className={`rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:opacity-50 ${
                            album.subscribed
                              ? 'border border-emerald-300 bg-white text-emerald-700 hover:bg-red-50 hover:border-red-300 hover:text-red-700'
                              : 'bg-stone-900 text-white hover:bg-stone-800'
                          }`}
                        >
                          {busy ? 'Syncing…' : album.subscribed ? 'Subscribed' : 'Subscribe'}
                        </button>
                      </div>
                    </div>

                    {album.subscribed && sub && (
                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-emerald-200/70 pt-2 text-[11px] text-stone-600">
                        <span className="inline-flex items-center gap-1 rounded-md bg-white px-2 py-0.5 font-mono text-stone-700 border border-stone-200">
                          <Tag className="h-3 w-3 text-emerald-600" />
                          {sub.tag_name}
                        </span>
                        <label className="flex items-center gap-1.5">
                          <input
                            type="checkbox"
                            checked={sub.remove_deleted}
                            onChange={(e) => handleToggleRemoveDeleted(sub, e.target.checked)}
                            className="h-3.5 w-3.5 rounded accent-stone-900"
                          />
                          Remove local copy if removed from Immich
                        </label>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        )}
      </div>

      {/* AI Tagging */}
      <div className="rounded-2xl border border-stone-200 bg-white p-6">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-indigo-600" />
            <h2 className="text-base font-semibold text-stone-900">Automatic AI Photo Tagging</h2>
          </div>
          <label className="flex items-center gap-2 text-sm font-medium text-stone-700">
            <input
              type="checkbox"
              checked={settings.ai_enabled}
              onChange={(e) => setSettings({ ...settings, ai_enabled: e.target.checked })}
              className="h-4 w-4 rounded accent-stone-900"
            />
            Enabled
          </label>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">OpenCLIP Model Size</label>
            <select
              value={settings.ai_model}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  ai_model: e.target.value as 'small' | 'medium' | 'large',
                })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            >
              <option value="small">Small — ViT-B-32 (Fastest)</option>
              <option value="medium">Medium — ViT-L-14 (Balanced)</option>
              <option value="large">Large — ViT-H-14 (Most Accurate)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Max Tags per Photo</label>
            <input
              type="number"
              min={1}
              max={20}
              value={settings.ai_max_tags}
              onChange={(e) =>
                setSettings({ ...settings, ai_max_tags: Number(e.target.value) })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
        </div>

        <div className="mt-4">
          <label className="mb-1 block text-xs font-medium text-stone-600">
            Minimum Confidence: {Math.round(settings.ai_min_confidence * 100)}%
          </label>
          <input
            type="range"
            min={0.05}
            max={0.8}
            step={0.05}
            value={settings.ai_min_confidence}
            onChange={(e) =>
              setSettings({ ...settings, ai_min_confidence: Number(e.target.value) })
            }
            className="w-full accent-stone-900"
          />
        </div>

        {aiStatus && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-stone-50 px-4 py-3 text-xs text-stone-600">
            <div>
              Engine:{' '}
              <strong className={aiStatus.ai_available ? 'text-emerald-700' : 'text-amber-700'}>
                {aiStatus.ai_available ? 'OpenCLIP Ready' : 'Not installed in this environment'}
              </strong>{' '}
              · Queued: <strong>{aiStatus.queued}</strong> · Processed:{' '}
              <strong>{aiStatus.processed}</strong>
            </div>
            <button
              type="button"
              onClick={handleRetagAll}
              className="flex items-center gap-1.5 rounded-lg border border-stone-300 bg-white px-3 py-1.5 font-medium text-stone-700 hover:bg-stone-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Retag All Photos
            </button>
          </div>
        )}
      </div>

      {/* Browserless */}
      <div className="rounded-2xl border border-stone-200 bg-white p-6">
        <div className="mb-4 flex items-center gap-2">
          <Globe className="h-5 w-5 text-sky-600" />
          <h2 className="text-base font-semibold text-stone-900">Browserless Webpage Capture</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Browserless URL</label>
            <input
              type="text"
              value={settings.browserless_url}
              onChange={(e) => setSettings({ ...settings, browserless_url: e.target.value })}
              placeholder="http://browserless:3000"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">API Token (optional)</label>
            <input
              type="password"
              value={settings.browserless_token}
              onChange={(e) => setSettings({ ...settings, browserless_token: e.target.value })}
              placeholder="••••••••"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>
        </div>
      </div>

      <div className="flex justify-end">
        <button
          type="submit"
          disabled={saving}
          className="rounded-xl bg-stone-900 px-6 py-2.5 text-sm font-medium text-white hover:bg-stone-800 disabled:opacity-50"
        >
          {saving ? 'Saving…' : 'Save Settings'}
        </button>
      </div>
    </form>
  )
}
