import { Notice, useFeedback } from '../components/Feedback'
import { useEffect, useState, type FormEvent } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useImmichAlbums } from '../components/ImmichAlbums'
import { Check, Globe, Images, Lock, LogOut, RefreshCw, Sparkles, Tag } from 'lucide-react'
import {
  api,
  type AIModel,
  type AIStatus,
  type AppSettings,
  type AuthStatus,
  type ImmichRemoteAlbum,
  type ImmichSubscription,
} from '../api/client'

export function SettingsPage({
  aiStatus,
  auth,
  onAuthChange,
  onSignedOut,
}: {
  aiStatus?: AIStatus
  auth?: AuthStatus
  onAuthChange?: (next: AuthStatus) => void
  onSignedOut?: () => void
}) {
  const queryClient = useQueryClient()
  const [models, setModels] = useState<AIModel[]>([])
  const [aiBusy, setAiBusy] = useState(false)
  const [aiError, setAiError] = useState<string | null>(null)

  const [settings, setSettings] = useState<AppSettings | null>(null)
  const [saving, setSaving] = useState(false)
  const feedback = useFeedback()
  const [loadError, setLoadError] = useState('')
  const [saveError, setSaveError] = useState('')

  // Account & login state
  const [accountUsername, setAccountUsername] = useState(auth?.username ?? '')
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmNewPassword, setConfirmNewPassword] = useState('')
  const [accountBusy, setAccountBusy] = useState(false)
  const [accountNotice, setAccountNotice] = useState<{ type: 'success' | 'error'; text: string } | null>(null)

  useEffect(() => {
    setAccountUsername(auth?.username ?? '')
  }, [auth?.username])

  // Immich state
  const [immichApiKey, setImmichApiKey] = useState('')
  const [immichAlbums, setImmichAlbums] = useState<ImmichRemoteAlbum[]>([])
  const albumQuery = useImmichAlbums()
  const subscriptions = albumQuery.data ?? []
  const subscriptionsById = new Map(subscriptions.map(album => [album.immich_album_id, album]))
  const [immichLoading, setImmichLoading] = useState(false)
  const [immichSyncingId, setImmichSyncingId] = useState<string | number | null>(null)
  const [immichSyncingAll, setImmichSyncingAll] = useState(false)
  const [immichNotice, setImmichNotice] = useState<{
    type: 'success' | 'error'
    text: string
  } | null>(null)

  function setAiStatus(status: AIStatus) {
    queryClient.setQueryData(['ai-status'], status)
  }

  async function loadImmichData(tryRemote = true) {
    if (settings) void queryClient.invalidateQueries({ queryKey: ['immich-subscriptions'] })
    queryClient.invalidateQueries({ queryKey: ['schedules'] })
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
    setLoadError('')
    try {
      const res = await api.getSettings()
      setSettings(res.settings)
      setModels(res.ai_models)
      setAiStatus(res.ai_status)
      const configured = Boolean(res.settings.immich_url && res.settings.immich_has_api_key)
      await loadImmichData(configured)
    } catch (error) {
      setLoadError((error as Error).message)
    }
  }

  useEffect(() => {
    load()
  }, [])

  if (loadError) return <Notice error retry={load}>Could not load settings. {loadError}</Notice>
  if (!settings) {
    return <div className="py-12 text-center text-sm text-stone-500">Loading settings…</div>
  }

  async function handleSave(e: React.FormEvent) {
    e.preventDefault()
    if (!settings) return
    setSaving(true)
    setSaveError('')
    try {
      const payload: Partial<AppSettings> & { immich_api_key?: string } = { ...settings }
      delete payload.ai_model
      delete payload.ai_enabled
      if (immichApiKey.trim()) {
        payload.immich_api_key = immichApiKey.trim()
      }
      const res = await api.updateSettings(payload)
      setSettings(res.settings)
      setAiStatus(res.ai_status)
      setImmichApiKey('')
      feedback.success('Settings saved')
    } catch (err) {
      setSaveError((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  // Save just the selection immediately, leaving unrelated form edits alone.
  async function selectModel(model: AIModel['id'], enabled = true) {
    if (!settings) return
    const previous = { ai_model: settings.ai_model, ai_enabled: settings.ai_enabled }
    setAiBusy(true)
    setAiError(null)
    setSettings({ ...settings, ai_model: model, ai_enabled: enabled })
    try {
      const res = await api.updateSettings({ ai_model: model, ai_enabled: enabled })
      setAiStatus(res.ai_status)
    } catch (err) {
      setSettings((prev) => prev && { ...prev, ...previous })
      setAiError((err as Error).message)
    } finally {
      setAiBusy(false)
    }
  }

  async function handleRetagAll() {
    if (!settings) return
    setAiBusy(true)
    setAiError(null)
    try {
      await api.updateSettings({
        ai_max_tags: settings.ai_max_tags, ai_min_confidence: settings.ai_min_confidence,
      })
      const res = await api.retagAll()
      setAiStatus(res.ai_status)
      feedback.success(`Queued ${res.queued} photo(s) for AI tagging`)
    } catch (err) {
      setAiError((err as Error).message)
    } finally {
      setAiBusy(false)
    }
  }

  const available = aiStatus?.ai_available && aiStatus.worker_enabled
  const state = aiStatus?.model_state ?? 'idle'
  const preparing = ['queued', 'checking', 'downloading', 'loading'].includes(state)
  const statusText = {
    idle: 'Select a model to download it, or upload a photo to start.',
    queued: 'Preparing model…',
    checking: 'Checking local files…',
    downloading: `Downloading model… ${aiStatus?.model_progress}%`,
    loading: 'Loading model…',
    ready: 'Ready to tag photos',
    error: 'Model preparation failed',
  }[state]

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
      setSettings((prev) => prev && {
        ...prev,
        immich_url: saved.settings.immich_url,
        immich_has_api_key: saved.settings.immich_has_api_key,
        immich_download_quality: saved.settings.immich_download_quality,
        immich_sync_interval_minutes: saved.settings.immich_sync_interval_minutes,
      })
      setImmichApiKey('')

      const test = await api.testImmich()
      const albumRes = await api.listImmichAlbums()
      setImmichAlbums(albumRes.albums)
      void queryClient.invalidateQueries({ queryKey: ['immich-subscriptions'] })
      setImmichNotice({ type: 'success', text: test.message })
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichLoading(false)
    }
  }

  function reportSync(errors: string[], summary: string) {
    setImmichNotice(errors.length
      ? { type: 'error', text: `${summary} ${errors.length} failed. ${errors[0]}` }
      : { type: 'success', text: summary })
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
        reportSync(res.errors, `Subscribed to “${album.album_name}”. Copied ${res.imported} new photos.`)
      }
      queryClient.invalidateQueries({ queryKey: ['content'] })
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
      reportSync(res.errors, `Synced “${sub.name}”. Added ${res.imported} and removed ${res.removed} from rotation.`)
      queryClient.invalidateQueries({ queryKey: ['content'] })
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
      setImmichAlbums(prev => prev.map(album => album.subscription?.id === sub.id
        ? { ...album, subscription: { ...album.subscription, remove_deleted: checked } }
        : album))
      void queryClient.invalidateQueries({ queryKey: ['immich-subscriptions'] })
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    }
  }

  async function handleSyncAll() {
    setImmichSyncingAll(true)
    setImmichNotice(null)
    try {
      const res = await api.syncAllImmich()
      reportSync(res.errors, `Synced ${res.synced} albums. Added ${res.imported} and removed ${res.removed} from rotation.`)
      queryClient.invalidateQueries({ queryKey: ['content'] })
      await loadImmichData(immichAlbums.length > 0)
    } catch (err) {
      setImmichNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setImmichSyncingAll(false)
    }
  }

  async function handleAccountSave(e: FormEvent) {
    e.preventDefault()
    setAccountNotice(null)
    if (!currentPassword) {
      setAccountNotice({ type: 'error', text: 'Enter your current password to make changes.' })
      return
    }
    if (newPassword && newPassword.length < 8) {
      setAccountNotice({ type: 'error', text: 'New password must be at least 8 characters.' })
      return
    }
    if (newPassword && newPassword !== confirmNewPassword) {
      setAccountNotice({ type: 'error', text: 'New passwords do not match.' })
      return
    }
    setAccountBusy(true)
    try {
      const next = await api.updateAccount({
        current_password: currentPassword,
        username: accountUsername.trim(),
        new_password: newPassword || undefined,
      })
      onAuthChange?.(next)
      setCurrentPassword('')
      setNewPassword('')
      setConfirmNewPassword('')
      setAccountNotice({
        type: 'success',
        text: 'Login updated. Other browsers have been signed out.',
      })
    } catch (err) {
      setAccountNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setAccountBusy(false)
    }
  }

  async function handleLogoutAll() {
    setAccountBusy(true)
    try {
      await api.authLogout(true)
      onSignedOut?.()
    } catch (err) {
      setAccountNotice({ type: 'error', text: (err as Error).message })
    } finally {
      setAccountBusy(false)
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-4xl leading-tight font-bold">Settings</h1>
        <p className="text-sm text-stone-500">
          Configure dashboard login, Immich album subscriptions, automatic AI photo tagging, and Browserless webpage capture.
        </p>
      </div>

      {feedback.toast}

      {auth?.auth_mode === 'session' && (
        <form onSubmit={handleAccountSave} className="rounded-2xl border border-stone-200 bg-surface p-6">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Lock className="h-5 w-5 text-action" />
              <h2 className="text-base font-semibold text-stone-900">Account &amp; Login</h2>
            </div>
            <button
              type="button"
              onClick={handleLogoutAll}
              disabled={accountBusy}
              className="flex items-center gap-1.5 rounded-lg border border-stone-300 bg-surface px-3 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out all devices
            </button>
          </div>
          <p className="mb-4 text-xs text-stone-500">
            Update the username or password used to sign in to InkyDocker. Changing either signs out other browsers.
          </p>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="account-username" className="mb-1 block text-xs font-medium text-stone-600">
                Username
              </label>
              <input
                id="account-username"
                type="text"
                required
                autoComplete="username"
                value={accountUsername}
                onChange={(e) => setAccountUsername(e.target.value)}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="account-current-password" className="mb-1 block text-xs font-medium text-stone-600">
                Current password
              </label>
              <input
                id="account-current-password"
                type="password"
                required
                autoComplete="current-password"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                placeholder="Required to confirm changes"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="account-new-password" className="mb-1 block text-xs font-medium text-stone-600">
                New password (optional)
              </label>
              <input
                id="account-new-password"
                type="password"
                minLength={8}
                autoComplete="new-password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                placeholder="Leave blank to keep current"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="account-confirm-password" className="mb-1 block text-xs font-medium text-stone-600">
                Confirm new password
              </label>
              <input
                id="account-confirm-password"
                type="password"
                minLength={8}
                autoComplete="new-password"
                value={confirmNewPassword}
                onChange={(e) => setConfirmNewPassword(e.target.value)}
                placeholder="Re-enter new password"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>
          </div>

          {accountNotice && (
            <div className="mt-4">
              <Notice error={accountNotice.type === 'error'}>{accountNotice.text}</Notice>
            </div>
          )}

          <div className="mt-4 flex justify-end">
            <button
              type="submit"
              disabled={accountBusy}
              className="rounded-xl bg-action px-4 py-2 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
            >
              {accountBusy ? 'Updating…' : 'Update login'}
            </button>
          </div>
        </form>
      )}

      <form onSubmit={handleSave} className="space-y-6">

      {/* Immich Photo Sync */}
      <div className="rounded-[1.25rem] bg-surface p-6">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Images className="h-5 w-5 text-action" />
            <h2 className="text-base font-semibold text-stone-900">Immich Album Sync</h2>
          </div>
          {subscriptions.length > 0 && (
            <button
              type="button"
              onClick={handleSyncAll}
              disabled={immichSyncingAll}
              className="flex items-center gap-1.5 rounded-full border border-stone-300 bg-surface px-3 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${immichSyncingAll ? 'animate-spin' : ''}`} />
              {immichSyncingAll ? 'Syncing…' : 'Sync All Now'}
            </button>
          )}
        </div>
        <p className="mb-4 text-xs text-stone-500">
          InkyDocker copies photos from subscribed albums into your Library. It never changes or deletes anything in Immich.
          Testing the connection saves your Immich settings first. Open an album in the Library to send or schedule single photos, or choose Rotate whole album to follow its additions and removals on a display.
        </p>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label htmlFor="hub-immich-ip-server-url" className="mb-1 block text-xs font-medium text-stone-600">
              Immich IP / Server URL
            </label>
            <input id="hub-immich-ip-server-url"
              type="text"
              value={settings.immich_url}
              onChange={(e) => setSettings({ ...settings, immich_url: e.target.value })}
              placeholder="http://192.168.1.10:2283"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            />
          </div>
          <div>
            <label htmlFor="hub-api-key" className="mb-1 block text-xs font-medium text-stone-600">API Key</label>
            <input id="hub-api-key"
              type="password"
              value={immichApiKey}
              onChange={(e) => setImmichApiKey(e.target.value)}
              placeholder={
                settings.immich_has_api_key ? 'Saved — leave blank to keep' : 'Paste Immich API key'
              }
              autoComplete="off"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            />
          </div>
          <div>
            <label htmlFor="hub-image-quality" className="mb-1 block text-xs font-medium text-stone-600">Image Quality</label>
            <select id="hub-image-quality"
              value={settings.immich_download_quality}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  immich_download_quality: e.target.value as 'preview' | 'original',
                })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            >
              <option value="preview">Preview · smaller download</option>
              <option value="original">Original · full resolution</option>
            </select>
          </div>
          <div>
            <label htmlFor="hub-auto-sync-interval-minutes" className="mb-1 block text-xs font-medium text-stone-600">
              Auto-Sync Interval (minutes)
            </label>
            <input id="hub-auto-sync-interval-minutes"
              type="number"
              min={0}
              value={settings.immich_sync_interval_minutes}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  immich_sync_interval_minutes: Math.max(0, Number(e.target.value) || 0),
                })
              }
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            />
          </div>
        </div>

        <p className="mt-2 text-xs text-stone-500">
          {settings.immich_sync_interval_minutes
            ? `Check albums every ${settings.immich_sync_interval_minutes} min. Set 0 for manual sync.`
            : 'Automatic sync is off. Choose Sync All Now to update your albums.'}
          {' '}Each display follows its own rotation schedule.
        </p>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-stone-500">
            Allow <code>album.read</code>, <code>asset.read</code> and <code>asset.view</code>.
            {settings.immich_download_quality === 'original' && (
              <span className="block">Originals also need <code>asset.download</code>.</span>
            )}
          </span>
          <button
            type="button"
            onClick={handleImmichConnect}
            disabled={immichLoading || aiBusy || saving}
            className="flex items-center gap-1.5 rounded-full bg-action px-4 py-2 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${immichLoading ? 'animate-spin' : ''}`} />
            {immichLoading ? 'Connecting…' : 'Save & test Immich'}
          </button>
        </div>

        {immichNotice && <div className="mt-4"><Notice error={immichNotice.type === 'error'}>{immichNotice.text}</Notice></div>}
        {albumQuery.isError && <Notice error retry={() => albumQuery.refetch()}>Could not load local albums.</Notice>}

        {/* Album subscription list */}
        {immichAlbums.length > 0 && (
          <div className="mt-5 space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wide text-stone-500">
              Immich Albums ({immichAlbums.length})
            </div>
            <div className="max-h-80 space-y-2 overflow-y-auto pr-1">
              {immichAlbums.map((remote) => {
                const sub = albumQuery.data ? subscriptionsById.get(remote.id) ?? null : remote.subscription
                const album = { ...remote, subscribed: !!sub?.enabled, subscription: sub }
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
                            className="rounded-lg border border-stone-300 bg-surface p-2 text-stone-600 hover:bg-stone-100 disabled:opacity-50"
                          >
                            <RefreshCw className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleToggleSubscribe(album)}
                          disabled={Boolean(busy)}
                          className={`rounded-full px-3 py-1.5 text-xs font-medium transition disabled:opacity-50 ${
                            album.subscribed
                              ? 'border border-emerald-300 bg-surface text-emerald-700 hover:bg-red-50 hover:border-red-300 hover:text-red-700'
                              : 'bg-action text-on-action hover:bg-action-hover'
                          }`}
                        >
                          {busy ? 'Syncing…' : album.subscribed ? 'Subscribed' : 'Subscribe'}
                        </button>
                      </div>
                    </div>

                    {album.subscribed && sub && (
                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-emerald-200/70 pt-2 text-[11px] text-stone-600">
                        <span className="inline-flex items-center gap-1 rounded-md bg-surface px-2 py-0.5 font-mono text-stone-700 border border-stone-200">
                          <Tag className="h-3 w-3 text-action" />
                          {sub.tag_name}
                        </span>
                        <label className="flex items-center gap-1.5">
                          <input
                            type="checkbox"
                            checked={sub.remove_deleted}
                            onChange={(e) => handleToggleRemoveDeleted(sub, e.target.checked)}
                            className="h-3.5 w-3.5 rounded accent-action"
                          />
                          Delete local copies of photos removed from this album
                        </label>
                      </div>
                    )}
                    {album.subscribed && sub && (
                      <p className="mt-1 text-[11px] text-stone-500">
                        {sub.remove_deleted
                          ? 'After a successful sync, InkyDocker keeps copies used by other subscribed albums.'
                          : 'Removed photos leave the rotation after a successful sync and stay in your Library.'}
                      </p>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        )}
      </div>

      {/* AI Tagging */}
      <div className="rounded-[1.25rem] bg-surface p-6">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-action" />
            <h2 className="text-base font-semibold text-stone-900">Automatic AI Photo Tagging</h2>
          </div>
          <label className="flex items-center gap-2 text-sm font-medium text-stone-700">
            <input
              type="checkbox"
              checked={settings.ai_enabled}
              disabled={aiBusy || saving}
              onChange={(e) => selectModel(settings.ai_model, e.target.checked)}
              className="h-4 w-4 rounded accent-action"
            />
            Enabled
          </label>
        </div>

        <p className="mb-3 text-xs leading-5 text-stone-500">
          Enabling tagging or selecting a model saves immediately. The selected model downloads when needed. Photos stay on your server.
        </p>
        <div className="grid gap-2 sm:grid-cols-3" role="group" aria-label="Photo tagging model">
          {models.map((model) => {
            const selected = model.id === settings.ai_model
            const size = model.download_bytes < 1e9
              ? `${Math.round(model.download_bytes / 1e6)} MB`
              : `${(model.download_bytes / 1e9).toFixed(2)} GB`
            return (
              <button
                type="button"
                key={model.id}
                aria-pressed={selected}
                disabled={!settings.ai_enabled || !available || aiBusy || saving}
                onClick={() => selectModel(model.id)}
                className={`flex flex-col gap-1 rounded-xl border p-3 text-left disabled:opacity-60 ${
                  selected ? 'border-action bg-tint' : 'border-stone-200 hover:border-action'
                }`}
              >
                <span className="flex w-full items-center gap-1 text-sm font-semibold capitalize">
                  {model.id}
                  {selected && <Check className="h-4 w-4 text-action" />}
                  <span className="ml-auto text-xs font-normal text-stone-500">{size}</span>
                </span>
                <span className="text-xs font-medium text-stone-800">{model.model_name}</span>
                <span className="text-xs leading-4 text-stone-500">{model.description}</span>
              </button>
            )
          })}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-stone-50 px-4 py-3 text-xs text-stone-600">
          <div className="min-w-0 flex-1 basis-52" role="status">
            {!settings.ai_enabled ? 'Automatic tagging is off.' :
              !aiStatus?.ai_available ? 'AI is not installed. Rebuild with INSTALL_AI=true.' :
              !aiStatus.worker_enabled ? 'The tagging worker is off. Set START_TAGGER_WORKER=true.' :
              <>
                <strong className={state === 'ready' ? 'text-emerald-700' : 'text-stone-800'}>
                  {aiStatus.model_id === settings.ai_model ? statusText : 'Changing model…'}
                </strong>
                {preparing && (
                  <progress aria-label="Model preparation" max={100}
                    value={state === 'downloading' ? aiStatus.model_progress : undefined}
                    className="mt-1 block h-1.5 w-full accent-action" />
                )}
                {aiStatus.model_error && (
                  <p className="mt-1 break-words text-red-700">{aiStatus.model_error}</p>
                )}
                <p className="mt-1">
                  Queued {aiStatus.queued} · Processed {aiStatus.processed}
                  {aiStatus.active_content_id && ' · Tagging…'}
                </p>
                {aiStatus.last_error && (
                  <p className="mt-1 break-words text-red-700">Last photo error — {aiStatus.last_error}</p>
                )}
              </>
            }
          </div>
          {settings.ai_enabled && available && (
            <button type="button"
              disabled={aiBusy || saving || preparing ||
                (state === 'ready' && Boolean(aiStatus?.queued || aiStatus?.active_content_id))}
              onClick={() => state === 'ready' ? handleRetagAll() : selectModel(settings.ai_model)}
              className="flex items-center gap-1.5 rounded-lg border border-stone-300 bg-surface px-3 py-1.5 font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${preparing ? 'animate-spin' : ''}`} />
              {state === 'error' ? 'Retry' : state === 'idle' ? 'Download Model' : 'Retag All Photos'}
            </button>
          )}
        </div>
        <p className="mt-2 text-xs text-stone-500">
          Retagging replaces AI tags and keeps your own tags and Immich albums.
        </p>
        {aiError && <p role="alert" className="mt-2 text-sm text-red-700">{aiError}</p>}

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <label className="text-xs font-medium text-stone-600">
            Max Tags per Photo
            <input type="number" min={1} max={20} required
              value={settings.ai_max_tags}
              onChange={(e) => setSettings({ ...settings, ai_max_tags: Number(e.target.value) })}
              className="mt-1 w-full rounded-xl border border-stone-300 px-3 py-2 text-sm"
            />
          </label>
          <label className="text-xs font-medium text-stone-600">
            Minimum match strength · {Math.round(settings.ai_min_confidence * 100)} / 100
            <input type="range" min={0.01} max={1} step={0.01}
              value={settings.ai_min_confidence}
              onChange={(e) => setSettings({ ...settings, ai_min_confidence: Number(e.target.value) })}
              className="mt-2 block w-full accent-action"
            />
            <span className="font-normal text-stone-500">Raise for fewer, stronger matches.</span>
          </label>
        </div>
      </div>

      {/* Browserless */}
      <div className="rounded-[1.25rem] bg-surface p-6">
        <div className="mb-4 flex items-center gap-2">
          <Globe className="h-5 w-5 text-action" />
          <h2 className="text-base font-semibold text-stone-900">Browserless Webpage Capture</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label htmlFor="hub-browserless-url" className="mb-1 block text-xs font-medium text-stone-600">Browserless URL</label>
            <input id="hub-browserless-url"
              type="text"
              value={settings.browserless_url}
              onChange={(e) => setSettings({ ...settings, browserless_url: e.target.value })}
              placeholder="http://browserless:3000"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            />
          </div>
          <div>
            <label htmlFor="hub-api-token-optional" className="mb-1 block text-xs font-medium text-stone-600">API Token (optional)</label>
            <input id="hub-api-token-optional"
              type="password"
              value={settings.browserless_token}
              onChange={(e) => setSettings({ ...settings, browserless_token: e.target.value })}
              placeholder="••••••••"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
            />
          </div>
        </div>
      </div>

      {saveError && <Notice error>{saveError}</Notice>}
      <div className="flex justify-end">
        <button
          type="submit"
          disabled={saving || aiBusy || immichLoading}
          className="rounded-full bg-action px-6 py-2.5 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
        >
          {saving ? 'Saving…' : 'Save Settings'}
        </button>
      </div>
      </form>
    </div>
  )
}
