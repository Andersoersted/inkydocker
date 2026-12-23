import { useEffect, useState } from 'react'
import Cropper, { type Area } from 'react-easy-crop'
import { Notice, useFeedback } from './Feedback'
import { Calendar, Columns2, Heart, RefreshCw, Send, Sparkles, X } from 'lucide-react'
import { api, type ContentItem, type CropConfig, type Device, type PhotoDraft } from '../api/client'
import { DeliveryStatus } from './DeliveryStatus'
import { Dialog } from './Dialog'
import { PhotoComparisonDialog } from './PhotoComparisonDialog'

interface CropStudioModalProps {
  item: ContentItem
  devices: Device[]
  deviceId: number | null
  onSelectDisplay: (id: number) => void
  onClose: () => void
  onUpdated: (savedDeviceId?: number) => void
  onSchedule: (item: ContentItem, deviceId: number) => void
}

function getAspectRatio(device: Device | undefined): number {
  if (!device?.resolution) return 800 / 480
  const [wStr, hStr] = device.resolution.toLowerCase().split('x')
  const w = Number(wStr) || 800
  const h = Number(hStr) || 480
  return device.orientation === 'portrait' ? h / w : w / h
}

export function CropStudioModal({
  item,
  devices,
  deviceId, onSelectDisplay,
  onClose,
  onUpdated,
  onSchedule,
}: CropStudioModalProps) {
  const [fitMode, setFitMode] = useState<'cover' | 'contain'>('cover')
  const [bgColor, setBgColor] = useState('#ffffff')
  const [crop, setCrop] = useState({ x: 0, y: 0 })
  const [zoom, setZoom] = useState(1)
  const [croppedPixels, setCroppedPixels] = useState<Area | null>(null)
  const [profile, setProfile] = useState<CropConfig['photo_profile']>('enhanced')
  const [previewing, setPreviewing] = useState(false)
  const [preview, setPreview] = useState<string>()
  const [previewError, setPreviewError] = useState(false)
  const [comparison, setComparison] = useState<PhotoDraft>()

  const [title, setTitle] = useState(item.title)
  const [draftTags, setDraftTags] = useState<string | null>(null)
  const tagsText = draftTags ?? item.tags.join(', ')
  const [favorite, setFavorite] = useState(item.favorite)

  const [busy, setBusy] = useState<string | null>(null)
  const feedback = useFeedback()
  const [cropAttempt, setCropAttempt] = useState(0)
  const [sentTo, setSentTo] = useState<number>()
  const [error, setError] = useState<string | null>(null)

  const activeDevice = devices.find((d) => d.id === deviceId)
  const aspect = getAspectRatio(activeDevice)

  const [loadedDevice, setLoadedDevice] = useState<number | null>(null)
  const [initialPixels, setInitialPixels] = useState<Area>()
  const [adjusted, setAdjusted] = useState(false)
  const loading = loadedDevice !== deviceId
  const missing = deviceId !== null && !activeDevice
  const canSave = !missing && !busy && !loading && (fitMode === 'contain' || !!croppedPixels)
  const inks = item.kind === 'photo' && activeDevice?.managed && activeDevice.resolution === '800x480' &&
    activeDevice.capabilities.includes('ac073tc1a-png-v1')
  // Keep the source coordinates until the user actually adjusts the frame.
  const pixels = adjusted ? croppedPixels : initialPixels ?? croppedPixels
  const cropSettings = {
    device_id: deviceId, x: pixels?.x ?? 0, y: pixels?.y ?? 0,
    width: pixels?.width ?? 0, height: pixels?.height ?? 0,
    fit_mode: fitMode, background_color: bgColor, photo_profile: profile,
  }
  const [w, h] = (activeDevice?.resolution ?? '800x480').toLowerCase().split('x').map(Number)
  const [targetW, targetH] = activeDevice?.orientation === 'portrait' ? [h, w] : [w, h]
  const enlarge = fitMode === 'cover' && pixels && pixels.width > 0 && pixels.height > 0
    ? Math.max(targetW / pixels.width, targetH / pixels.height) : 1
  const draft = previewing && inks && !loading ? JSON.stringify(cropSettings) : null

  useEffect(() => {
    setPreview(undefined)
    setPreviewError(false)
    if (!draft || !deviceId) return
    const controller = new AbortController()
    let url: string | undefined
    api.previewCrop(item.id, deviceId, draft, controller.signal).then(blob => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(blob)
      setPreview(url)
    }).catch(() => {
      if (!controller.signal.aborted) setPreviewError(true)
    })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [deviceId, draft, item.id])

  useEffect(() => {
    if (!deviceId || missing) return
    let cancelled = false
    setLoadedDevice(null)
    setComparison(undefined)
    setPreviewing(false)
    setError(null)
    feedback.clear()
    setSentTo(undefined)
    api.getCrop(item.id, deviceId).then(({ crop: saved }) => {
      if (cancelled) return
      const pixels = saved && saved.width > 0 && saved.height > 0
        ? { x: saved.x, y: saved.y, width: saved.width, height: saved.height }
        : undefined
      setInitialPixels(pixels)
      setCroppedPixels(null)
      setAdjusted(false)
      setCrop({ x: 0, y: 0 })
      setZoom(1)
      setFitMode(saved?.fit_mode ?? 'cover')
      setProfile(saved?.photo_profile ?? 'enhanced')
      setBgColor(saved?.background_color || '#ffffff')
      setLoadedDevice(deviceId)
    }).catch(() => {
      if (!cancelled) setError('Could not load the saved crop.')
    })
    return () => { cancelled = true }
  }, [item.id, deviceId, missing, cropAttempt])

  async function saveCropAndMetadata() {
    await api.updateContent(item.id, {
      title,
      ...(draftTags !== null && {
        tags: draftTags.split(',').map((t) => t.trim()).filter(Boolean),
      }),
      favorite,
    })
    if (deviceId) {
      await api.saveCrop(item.id, cropSettings)
    }
    onUpdated(deviceId ?? undefined)
  }

  async function handleSave() {
    setBusy('saving')
    setError(null)
    feedback.clear()
    try {
      await saveCropAndMetadata()
      feedback.success('Saved crop & metadata')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function handleSend() {
    if (!deviceId || missing) return
    setBusy('sending')
    setError(null)
    feedback.clear()
    try {
      await saveCropAndMetadata()
      const delivery = await api.sendContent(item.id, deviceId)
      setSentTo(deviceId)
      if (delivery.status !== 'queued') feedback.success(`Sent to ${activeDevice?.friendly_name ?? 'display'}!`)
      onUpdated()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function handleSchedule() {
    if (!deviceId || missing) return
    setBusy('scheduling')
    setError(null)
    feedback.clear()
    try {
      await saveCropAndMetadata()
      onSchedule({ ...item, title }, deviceId)
      onClose()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function handleAutoTag() {
    setBusy('tagging')
    setError(null)
    feedback.clear()
    try {
      if (draftTags !== null) {
        await api.updateContent(item.id, {
          tags: draftTags.split(',').map((t) => t.trim()).filter(Boolean),
        })
        setDraftTags(null)
      }
      const res = await api.tagContent(item.id)
      if (res.queued) {
        feedback.success('Preparing the model. Tags will appear when ready.')
      } else {
        setDraftTags(null)
        feedback.success(`Tagged: ${res.tags.join(', ') || 'no matches'}`)
      }
      onUpdated()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  async function handleRefresh() {
    setBusy('refreshing')
    setError(null)
    feedback.clear()
    try {
      await api.refreshContent(item.id)
      feedback.success('Content refreshed!')
      onUpdated()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  return (
    <Dialog titleId="crop-title" className="w-5xl" busy={!!busy} onClose={onClose}>
      <div className="flex max-h-[92dvh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-surface shadow-2xl">
        <div className="flex items-center justify-between border-b border-stone-200 px-6 py-4">
          <div>
            <h2 id="crop-title" className="text-lg font-semibold text-stone-900">Display &amp; Crop Studio</h2>
            <p className="text-xs text-stone-500">
              Frame how this {item.kind} appears on your e-ink display
            </p>
          </div>
          <button
            aria-label="Close crop studio" disabled={!!busy}
            onClick={onClose}
            className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-100 hover:text-stone-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 overflow-y-auto lg:grid-cols-5">
          {/* Left: Interactive Canvas */}
          <div className="relative flex min-h-[360px] flex-col bg-stone-950 lg:col-span-3">
            {loading ? (
              <div className="m-auto text-sm text-slate-300">{error ? 'Crop unavailable' : 'Loading crop…'}</div>
            ) : fitMode === 'cover' ? (
              <div className="relative flex-1">
                <Cropper
                  key={deviceId}
                  image={item.media_url}
                  initialCroppedAreaPixels={initialPixels}
                  onInteractionStart={() => setAdjusted(true)}
                  crop={crop}
                  zoom={zoom}
                  aspect={aspect}
                  onCropChange={setCrop}
                  onZoomChange={setZoom}
                  onCropComplete={(_area, areaPixels) => setCroppedPixels(areaPixels)}
                />
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8">
                <div
                  className="flex items-center justify-center overflow-hidden rounded-lg shadow-xl ring-2 ring-white/20"
                  style={{
                    aspectRatio: `${aspect}`,
                    height: aspect >= 1 ? 'auto' : '320px',
                    width: aspect >= 1 ? '100%' : 'auto',
                    maxWidth: '480px',
                    backgroundColor: bgColor,
                  }}
                >
                  <img
                    src={item.media_url}
                    alt={item.title}
                    className="h-full w-full object-contain"
                  />
                </div>
              </div>
            )}

            {draft && (
              <button type="button" aria-label="Return to crop" onClick={() => setPreviewing(false)}
                className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-stone-950 p-4 text-sm text-white">
                {preview ? (
                  <>
                    <img alt="Seven-colour ink preview" src={preview} className="min-h-0 max-w-full object-contain" />
                    <span className="text-xs text-stone-300">Ink pattern · Actual colours depend on the light</span>
                  </>
                ) : previewError ? 'Preview unavailable. Tap to return.' : 'Preparing ink preview…'}
              </button>
            )}
            {!loading && fitMode === 'cover' && (
              <div className="flex items-center gap-4 border-t border-stone-800 bg-stone-950/90 px-5 py-3 text-xs text-slate-300">
                <span>Zoom</span>
                <input
                  aria-label="Crop zoom"
                  disabled={!!draft}
                  type="range"
                  min={1}
                  max={3}
                  step={0.05}
                  value={zoom}
                  onChange={(e) => {
                    setAdjusted(true)
                    setZoom(Number(e.target.value))
                  }}
                  className="flex-1 accent-white"
                />
                <span>{Math.round(zoom * 100)}%</span>
              </div>
            )}
          </div>

          {/* Right: Controls */}
          <div className="flex min-w-0 flex-col justify-between gap-5 p-4 sm:p-6 lg:col-span-2">
            <div className="space-y-4">
              {error && <Notice error retry={loading && !missing ? () => setCropAttempt(n => n + 1) : undefined}>{error}</Notice>}
              {feedback.message}
              {activeDevice?.delivery_status && sentTo === deviceId && (
                <div className="flex items-center gap-2 text-xs text-stone-600" role="status">
                  {activeDevice.friendly_name}
                  <DeliveryStatus status={activeDevice.delivery_status} />
                </div>
              )}

              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">Target display</label>
                {missing && <p role="alert">This display is no longer available. Choose another display.</p>}
                <select
                  aria-label="Target display"
                  disabled={!!busy}
                  value={activeDevice?.id ?? ''}
                  onChange={(e) => onSelectDisplay(Number(e.target.value))}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                >
                  {!activeDevice && <option disabled value="">{devices.length ? 'Choose a display' : 'No displays configured'}</option>}
                  {devices.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.friendly_name} ({d.resolution} · {d.orientation})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">Display Framing</label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => { setPreviewing(false); setFitMode('cover') }}
                    className={`rounded-full border px-3 py-2 text-xs font-medium ${
                      fitMode === 'cover'
                        ? 'border-action bg-action text-on-action'
                        : 'border-stone-200 text-stone-700 hover:bg-stone-50'
                    }`}
                  >
                    Fill &amp; Crop
                  </button>
                  <button
                    type="button"
                    onClick={() => { setPreviewing(false); setFitMode('contain') }}
                    className={`rounded-full border px-3 py-2 text-xs font-medium ${
                      fitMode === 'contain'
                        ? 'border-action bg-action text-on-action'
                        : 'border-stone-200 text-stone-700 hover:bg-stone-50'
                    }`}
                  >
                    Fit Whole Image
                  </button>
                </div>
                {!loading && enlarge > 1.005 && pixels && (
                  <p role="status" className="mt-2 text-xs leading-5 text-amber-800 dark:text-amber-300">
                    This {Math.round(pixels.width)} × {Math.round(pixels.height)} crop will be enlarged {Math.round((enlarge - 1) * 100)}% to fill {targetW} × {targetH}.
                    {' '}{zoom > 1 ? 'Zoom out for more detail.' : 'Try a larger original or Fit Whole Image.'}
                  </p>
                )}
                {fitMode === 'contain' && (
                  <div className="mt-2 flex items-center gap-2 text-xs text-stone-600">
                    <span>Matte background:</span>
                    {['#ffffff', '#f5f5f4', '#18181b'].map((c) => (
                      <button
                        key={c}
                        type="button"
                        onClick={() => setBgColor(c)}
                        className={`h-5 w-5 rounded-full border ${
                          bgColor === c ? 'ring-2 ring-stone-900 ring-offset-1' : 'border-stone-300'
                        }`}
                        style={{ backgroundColor: c }}
                      />
                    ))}
                  </div>
                )}
              </div>

              {inks && !loading && (
                <fieldset className="border-t border-stone-200 pt-4">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-stone-600">Seven-colour photo</span>
                    <button type="button" disabled={!canSave} aria-pressed={previewing}
                      className="text-xs font-semibold text-action hover:underline disabled:opacity-50"
                      onClick={() => setPreviewing(!previewing)}>
                      {previewing ? 'Edit crop' : 'Preview inks'}
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    {(['natural', 'enhanced', 'vivid'] as const).map(value => (
                      <button key={value} type="button" aria-pressed={profile === value}
                        onClick={() => setProfile(value)}
                        className={`rounded-lg border py-2 text-xs font-medium ${profile === value
                          ? 'border-action bg-tint text-action' : 'border-stone-200 text-stone-600 hover:bg-stone-50'}`}>
                        {value[0].toUpperCase() + value.slice(1)}
                      </button>
                    ))}
                  </div>
                  <p className="mt-2 text-xs text-stone-500">
                    {profile === 'natural' ? 'Original tones with no sharpening.' :
                      profile === 'enhanced' ? 'Gentle contrast and sharper detail.' : 'Stronger colour and contrast.'}
                  </p>
                  <button type="button" disabled={!canSave} onClick={() => setComparison(cropSettings)}
                    className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl border border-stone-300 px-3 py-2.5 text-xs font-semibold text-action hover:bg-tint disabled:opacity-50">
                    <Columns2 className="size-4" /> Compare with Pimoroni
                  </button>
                </fieldset>
              )}
              <div className="border-t border-stone-200 pt-4">
                <div className="mb-2 flex items-center justify-between">
                  <label className="text-xs font-medium text-stone-600">Title</label>
                  <button
                    type="button"
                    onClick={() => setFavorite((f) => !f)}
                    className={`flex items-center gap-1 rounded-lg px-2 py-1 text-xs ${
                      favorite ? 'bg-rose-50 text-rose-600' : 'text-stone-500 hover:bg-stone-100'
                    }`}
                  >
                    <Heart className={`h-3.5 w-3.5 ${favorite ? 'fill-rose-500' : ''}`} />
                    {favorite ? 'Favorited' : 'Favorite'}
                  </button>
                </div>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label className="text-xs font-medium text-stone-600">Tags (comma-separated)</label>
                  <button
                    type="button"
                    disabled={busy !== null}
                    onClick={handleAutoTag}
                    className="flex items-center gap-1 text-xs font-medium text-action hover:text-action-hover disabled:opacity-50"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    {busy === 'tagging' ? 'Tagging…' : 'Auto-Tag with AI'}
                  </button>
                </div>
                <input
                  type="text"
                  value={tagsText}
                  onChange={(e) => setDraftTags(e.target.value)}
                  placeholder="nature, mountain, summer"
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>

              {item.kind !== 'photo' && (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={handleRefresh}
                  className="flex w-full items-center justify-center gap-2 rounded-full border border-stone-300 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${busy === 'refreshing' ? 'animate-spin' : ''}`} />
                  Refresh {item.kind === 'webpage' ? 'Webpage Snapshot' : 'Smart Widget'}
                </button>
              )}
            </div>

            <div className="space-y-2 border-t border-stone-200 pt-4">
              <button
                type="button"
                disabled={!deviceId || !canSave}
                onClick={handleSend}
                className="flex w-full items-center justify-center gap-2 rounded-full bg-action px-4 py-2.5 text-sm font-medium text-on-action transition hover:bg-action-hover disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                {busy === 'sending' ? 'Sending to Display…' : 'Save & Send to ' + (activeDevice?.friendly_name ?? 'display')}
              </button>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={!canSave}
                  onClick={handleSave}
                  className="rounded-full border border-stone-300 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-50"
                >
                  {busy === 'saving' ? 'Saving…' : 'Save Only'}
                </button>
                <button
                  type="button"
                  disabled={!deviceId || !canSave}
                  onClick={handleSchedule}
                  className="flex items-center justify-center gap-1.5 rounded-full border border-stone-300 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-50"
                >
                  <Calendar className="h-3.5 w-3.5" /> Schedule
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
      {comparison && inks && activeDevice && (
        <PhotoComparisonDialog item={item} device={activeDevice} crop={comparison}
          onClose={() => setComparison(undefined)} onSent={onUpdated} />
      )}
    </Dialog>
  )
}
