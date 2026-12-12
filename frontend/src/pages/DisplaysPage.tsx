import { useState } from 'react'
import { Monitor, Plus, RefreshCw, Search, Trash2, Wifi, WifiOff } from 'lucide-react'
import { api, type Device } from '../api/client'

interface DisplaysPageProps {
  devices: Device[]
  onChanged: () => void
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6']

export function DisplaysPage({ devices, onChanged }: DisplaysPageProps) {
  const [friendlyName, setFriendlyName] = useState('')
  const [address, setAddress] = useState('')
  const [resolution, setResolution] = useState('800x480')
  const [displayName, setDisplayName] = useState('')
  const [orientation, setOrientation] = useState<'landscape' | 'portrait'>('landscape')
  const [color, setColor] = useState(COLORS[0])
  const [probing, setProbing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  async function handleProbe() {
    if (!address.trim()) return
    setProbing(true)
    setMsg(null)
    try {
      const res = await api.probeDevice(address.trim())
      if (res.info) {
        setDisplayName(res.info.display_name)
        setResolution(res.info.resolution)
        setMsg(`Detected: ${res.info.display_name} (${res.info.resolution})`)
      }
    } catch (e) {
      setMsg(`Could not reach device: ${(e as Error).message}`)
    } finally {
      setProbing(false)
    }
  }

  async function handleAdd(e: React.FormEvent) {
    e.preventDefault()
    setSaving(true)
    setMsg(null)
    try {
      await api.createDevice({
        friendly_name: friendlyName,
        address,
        resolution,
        display_name: displayName || 'E-Ink Display',
        orientation,
        color,
      })
      setFriendlyName('')
      setAddress('')
      setDisplayName('')
      onChanged()
    } catch (err) {
      setMsg((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  async function handleTest(id: number) {
    await api.testDevice(id)
    onChanged()
  }

  async function handleFlipOrientation(device: Device) {
    const next = device.orientation === 'landscape' ? 'portrait' : 'landscape'
    await api.updateDevice(device.id, { orientation: next, sync_remote: true })
    onChanged()
  }

  async function handleDelete(device: Device) {
    if (!confirm(`Remove display "${device.friendly_name}"?`)) return
    await api.deleteDevice(device.id)
    onChanged()
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
      {/* Add Display Form */}
      <div className="rounded-2xl border border-stone-200 bg-white p-6">
        <h2 className="mb-1 text-base font-semibold text-stone-900">Add E-Ink Display</h2>
        <p className="mb-4 text-xs text-stone-500">
          Enter your Raspberry Pi / Inky receiver IP and click Auto-Detect.
        </p>

        {msg && (
          <div className="mb-4 rounded-xl bg-stone-100 px-3.5 py-2 text-xs text-stone-700">
            {msg}
          </div>
        )}

        <form onSubmit={handleAdd} className="space-y-3.5">
          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Friendly Name</label>
            <input
              type="text"
              required
              value={friendlyName}
              onChange={(e) => setFriendlyName(e.target.value)}
              placeholder="Living Room Frame"
              className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Device Address</label>
            <div className="flex gap-2">
              <input
                type="text"
                required
                value={address}
                onChange={(e) => setAddress(e.target.value)}
                placeholder="192.168.1.50:5000"
                className="flex-1 rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              />
              <button
                type="button"
                disabled={probing}
                onClick={handleProbe}
                className="flex items-center gap-1 rounded-xl border border-stone-300 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-50"
              >
                <Search className="h-3.5 w-3.5" />
                {probing ? '…' : 'Detect'}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Resolution</label>
              <input
                type="text"
                required
                value={resolution}
                onChange={(e) => setResolution(e.target.value)}
                placeholder="800x480"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Orientation</label>
              <select
                value={orientation}
                onChange={(e) => setOrientation(e.target.value as 'landscape' | 'portrait')}
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
              >
                <option value="landscape">Landscape</option>
                <option value="portrait">Portrait</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-stone-600">Badge Color</label>
            <div className="flex gap-2">
              {COLORS.map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => setColor(c)}
                  className={`h-6 w-6 rounded-full ${
                    color === c ? 'ring-2 ring-stone-900 ring-offset-2' : ''
                  }`}
                  style={{ backgroundColor: c }}
                />
              ))}
            </div>
          </div>

          <button
            type="submit"
            disabled={saving}
            className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-stone-900 px-4 py-2.5 text-sm font-medium text-white hover:bg-stone-800 disabled:opacity-50"
          >
            <Plus className="h-4 w-4" />
            {saving ? 'Adding…' : 'Add Display'}
          </button>
        </form>
      </div>

      {/* Connected Displays List */}
      <div className="space-y-3 lg:col-span-2">
        <h2 className="text-base font-semibold text-stone-900">
          Configured Displays ({devices.length})
        </h2>
        {devices.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-stone-300 bg-white py-16 text-center text-sm text-stone-500">
            No displays registered yet.
          </div>
        ) : (
          devices.map((d) => (
            <div
              key={d.id}
              className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-stone-200 bg-white p-4"
            >
              <div className="flex items-center gap-4">
                <div className="relative h-16 w-24 overflow-hidden rounded-xl border border-stone-200 bg-stone-100">
                  {d.last_sent ? (
                    <img
                      src={d.last_sent.thumbnail_url}
                      alt={d.last_sent.title}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-stone-400">
                      <Monitor className="h-6 w-6" />
                    </div>
                  )}
                  <span
                    className="absolute bottom-1 left-1 h-2.5 w-2.5 rounded-full ring-2 ring-white"
                    style={{ backgroundColor: d.color }}
                  />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-semibold text-stone-900">{d.friendly_name}</h3>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        d.online
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-stone-100 text-stone-500'
                      }`}
                    >
                      {d.online ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
                      {d.online ? 'Online' : 'Offline'}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-stone-500">
                    {d.address} · {d.display_name} · {d.resolution} · {d.orientation}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleFlipOrientation(d)}
                  className="rounded-xl border border-stone-200 px-3 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-100"
                >
                  Flip to {d.orientation === 'landscape' ? 'Portrait' : 'Landscape'}
                </button>
                <button
                  type="button"
                  onClick={() => handleTest(d.id)}
                  title="Check connection"
                  className="rounded-xl border border-stone-200 p-1.5 text-stone-600 hover:bg-stone-100"
                >
                  <RefreshCw className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(d)}
                  title="Delete display"
                  className="rounded-xl border border-stone-200 p-1.5 text-stone-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}
