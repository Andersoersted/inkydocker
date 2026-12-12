import { useEffect, useState } from 'react'
import { Check, Globe, RefreshCw, Sparkles } from 'lucide-react'
import { api, type AIStatus, type AppSettings } from '../api/client'

export function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings | null>(null)
  const [aiStatus, setAiStatus] = useState<AIStatus | null>(null)
  const [saving, setSaving] = useState(false)
  const [toast, setToast] = useState<string | null>(null)

  async function load() {
    const res = await api.getSettings()
    setSettings(res.settings)
    setAiStatus(res.ai_status)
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
      const res = await api.updateSettings(settings)
      setSettings(res.settings)
      setToast('Settings saved')
      setTimeout(() => setToast(null), 2500)
    } finally {
      setSaving(false)
    }
  }

  async function handleRetagAll() {
    const res = await api.retagAll()
    setAiStatus(res.ai_status)
    setToast(`Queued ${res.queued} photo(s) for AI tagging`)
    setTimeout(() => setToast(null), 3000)
  }

  return (
    <form onSubmit={handleSave} className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-stone-900">Settings</h1>
        <p className="text-sm text-stone-500">
          Configure automatic AI photo tagging and your Browserless webpage capture service.
        </p>
      </div>

      {toast && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-700">
          <Check className="h-4 w-4" /> {toast}
        </div>
      )}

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
