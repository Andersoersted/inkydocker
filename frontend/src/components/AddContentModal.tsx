import { Dialog } from './Dialog'
import { useState, type DragEvent } from 'react'
import { CloudSun, FileText, Globe, ImagePlus, Rss, Upload, X } from 'lucide-react'
import { api } from '../api/client'

interface AddContentModalProps {
  onClose: () => void
  onCreated: () => void
}

type Tab = 'photo' | 'webpage' | 'widget'

export function AddContentModal({ onClose, onCreated }: AddContentModalProps) {
  const [tab, setTab] = useState<Tab>('photo')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Photo upload
  const [dragging, setDragging] = useState(false)

  // Webpage
  const [webTitle, setWebTitle] = useState('')
  const [webUrl, setWebUrl] = useState('')

  // Smart widget
  const [widgetType, setWidgetType] = useState<'weather' | 'note' | 'rss'>('weather')
  const [widgetTitle, setWidgetTitle] = useState('')
  const [location, setLocation] = useState('Copenhagen')
  const [units, setUnits] = useState<'metric' | 'imperial'>('metric')
  const [theme, setTheme] = useState<'light' | 'dark'>('light')
  const [headline, setHeadline] = useState('Good Morning')
  const [body, setBody] = useState('')
  const [footer, setFooter] = useState('')
  const [feedUrl, setFeedUrl] = useState('https://feeds.bbci.co.uk/news/world/rss.xml')

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return
    setBusy(true)
    setError(null)
    try {
      const res = await api.uploadPhotos(files)
      if (res.errors.length > 0 && res.items.length === 0) {
        setError(res.errors.join(', '))
      } else {
        onCreated()
        onClose()
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    handleFiles(e.dataTransfer.files)
  }

  async function handleCreateWebpage(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.createWebpage({ title: webTitle, url: webUrl })
      onCreated()
      onClose()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleCreateWidget(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const widget_config =
        widgetType === 'weather'
          ? { location, units, theme }
          : widgetType === 'note'
            ? { headline, body, footer, theme }
            : { feed_url: feedUrl, title: widgetTitle || 'Headlines', max_items: 5, theme }

      const fallbackTitle =
        widgetType === 'weather'
          ? `Weather — ${location}`
          : widgetType === 'note'
            ? headline || 'Daily Note'
            : 'RSS Headlines'

      await api.createWidget({
        widget_type: widgetType,
        title: widgetTitle.trim() || fallbackTitle,
        widget_config,
      })
      onCreated()
      onClose()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog titleId="add-title" busy={busy} onClose={onClose} className="w-xl">
      <div className="max-h-[92dvh] w-full max-w-xl overflow-y-auto rounded-2xl bg-surface shadow-2xl">
        <div className="flex items-center justify-between border-b border-stone-200 px-6 py-4">
          <h2 id="add-title" className="text-lg font-semibold text-stone-900">Add to Library</h2>
          <button
            aria-label="Close Add Content" disabled={busy} onClick={onClose}
            className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-100 hover:text-stone-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid grid-cols-3 gap-1 border-b border-stone-200 bg-stone-50 p-2 sm:p-3">
          {(
            [
              ['photo', 'Photos', ImagePlus],
              ['webpage', 'Webpages', Globe],
              ['widget', 'Widgets', CloudSun],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              key={key} disabled={busy} aria-pressed={tab === key}
              type="button"
              onClick={() => {
                setTab(key)
                setError(null)
              }}
              className={`flex flex-col items-center justify-center gap-1.5 rounded-full px-1 py-2 text-xs sm:flex-row sm:text-sm font-medium transition ${
                tab === key
                  ? 'bg-action text-on-action'
                  : 'text-stone-600 hover:bg-stone-200/70'
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </div>

        <div className="p-6">
          {error && (
            <div role="alert" className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              {error}
            </div>
          )}

          {tab === 'photo' && (
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition ${
                dragging
                  ? 'border-stone-900 bg-stone-100'
                  : 'border-stone-300 bg-stone-50/60 hover:border-stone-400'
              }`}
            >
              <Upload className="mb-3 h-9 w-9 text-stone-400" />
              <p className="text-sm font-medium text-stone-800">
                Drop your images here, or click to browse
              </p>
              <p className="mt-1 text-xs text-stone-500">
                Supports JPEG, PNG, WebP, GIF, and HEIC — automatically AI-tagged in the background
              </p>
              <label className="mt-5 cursor-pointer rounded-full bg-action px-5 py-2.5 text-sm font-medium text-on-action transition hover:bg-action-hover">
                {busy ? 'Uploading…' : 'Choose Photos'}
                <input
                  type="file"
                  multiple
                  accept="image/*,.heic,.heif"
                  disabled={busy}
                  className="hidden"
                  onChange={(e) => handleFiles(e.target.files)}
                />
              </label>
            </div>
          )}

          {tab === 'webpage' && (
            <form onSubmit={handleCreateWebpage} className="space-y-4">
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">Title</label>
                <input
                  type="text"
                  required
                  value={webTitle}
                  onChange={(e) => setWebTitle(e.target.value)}
                  placeholder="Home Assistant Dashboard"
                  className="w-full rounded-xl border border-stone-300 px-3.5 py-2.5 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">Website URL</label>
                <input
                  type="url"
                  required
                  value={webUrl}
                  onChange={(e) => setWebUrl(e.target.value)}
                  placeholder="https://example.com"
                  className="w-full rounded-xl border border-stone-300 px-3.5 py-2.5 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <p className="text-xs text-stone-500">
                Captured via your configured Browserless instance (see Settings). Can auto-refresh every time it&apos;s scheduled!
              </p>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  disabled={busy} onClick={onClose}
                  className="rounded-xl px-4 py-2 text-sm text-stone-600 hover:bg-stone-100"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-full bg-action px-5 py-2 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
                >
                  {busy ? 'Capturing…' : 'Capture Webpage'}
                </button>
              </div>
            </form>
          )}

          {tab === 'widget' && (
            <form onSubmit={handleCreateWidget} className="space-y-4">
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    ['weather', 'Weather', CloudSun],
                    ['note', 'Note & Date', FileText],
                    ['rss', 'RSS Digest', Rss],
                  ] as const
                ).map(([key, label, Icon]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setWidgetType(key)}
                    className={`flex flex-col items-center gap-1.5 rounded-xl border p-3 text-xs font-medium transition ${
                      widgetType === key
                        ? 'border-action bg-action text-on-action'
                        : 'border-stone-200 bg-surface text-stone-700 hover:border-stone-400'
                    }`}
                  >
                    <Icon className="h-5 w-5" />
                    {label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-600">Widget Name</label>
                  <input
                    type="text"
                    value={widgetTitle}
                    onChange={(e) => setWidgetTitle(e.target.value)}
                    placeholder="Optional display title"
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-600">Theme</label>
                  <select
                    value={theme}
                    onChange={(e) => setTheme(e.target.value as 'light' | 'dark')}
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                  >
                    <option value="light">Paper Light (E-Ink)</option>
                    <option value="dark">High-Contrast Dark</option>
                  </select>
                </div>
              </div>

              {widgetType === 'weather' && (
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">City / Location</label>
                    <input
                      type="text"
                      required
                      value={location}
                      onChange={(e) => setLocation(e.target.value)}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">Units</label>
                    <select
                      value={units}
                      onChange={(e) => setUnits(e.target.value as 'metric' | 'imperial')}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                    >
                      <option value="metric">Celsius (°C, km/h)</option>
                      <option value="imperial">Fahrenheit (°F, mph)</option>
                    </select>
                  </div>
                </div>
              )}

              {widgetType === 'note' && (
                <div className="space-y-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">Headline</label>
                    <input
                      type="text"
                      required
                      value={headline}
                      onChange={(e) => setHeadline(e.target.value)}
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">Message / Quote</label>
                    <textarea
                      rows={3}
                      required
                      value={body}
                      onChange={(e) => setBody(e.target.value)}
                      placeholder="Write a note, reminder, or quote to show on your e-ink display..."
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-600">Footer (optional)</label>
                    <input
                      type="text"
                      value={footer}
                      onChange={(e) => setFooter(e.target.value)}
                      placeholder="— Author or family note"
                      className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                    />
                  </div>
                </div>
              )}

              {widgetType === 'rss' && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-600">RSS / Atom Feed URL</label>
                  <input
                    type="url"
                    required
                    value={feedUrl}
                    onChange={(e) => setFeedUrl(e.target.value)}
                    className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                  />
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  disabled={busy} onClick={onClose}
                  className="rounded-xl px-4 py-2 text-sm text-stone-600 hover:bg-stone-100"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-full bg-action px-5 py-2 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
                >
                  {busy ? 'Rendering…' : 'Create Smart Widget'}
                </button>
              </div>
            </form>
          )}
        </div>
      </div>
    </Dialog>
  )
}
