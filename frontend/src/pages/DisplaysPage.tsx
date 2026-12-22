import { useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ChevronDown,
  ChevronRight,
  CalendarDays,
  Images,
  Plus,
  Radar,
  RefreshCw,
  Search,
  Sliders,
  Trash2,
} from 'lucide-react'
import { api, type Device, type DiscoveredNode } from '../api/client'
import { PiWizard } from '../components/PiWizard'
import { Connection } from '../components/DisplayBar'
import { useConfirmation } from '../components/Dialog'
import { useFeedback } from '../components/Feedback'
import { COLORS, NodeControlPanel } from '../components/NodeControlPanel'
import { DeliveryStatus } from '../components/DeliveryStatus'
import { DisplayFrame } from '../components/DisplayFrame'

interface DisplaysPageProps {
  devices: Device[]
  onChanged: () => void
  onSelectDisplay: (id: number) => void
  onChooseContent: (id: number) => void
  onViewSchedule: (id: number) => void
}

export function DisplaysPage({ devices, onSelectDisplay, onChanged, onChooseContent, onViewSchedule }: DisplaysPageProps) {
  const { ask, dialog } = useConfirmation()
  const feedback = useFeedback()
  const scroll = useRef(0)
  function manage(id: number) {
    scroll.current = window.scrollY
    onSelectDisplay(id)
    setActiveNodeId(id)
    window.scrollTo(0, 0)
  }
  const queryClient = useQueryClient()
  const [activeNodeId, setActiveNodeId] = useState<number | null>(null)

  // Manual form state
  const [friendlyName, setFriendlyName] = useState('')
  const [address, setAddress] = useState('')
  const [apiToken, setApiToken] = useState('')
  const [resolution, setResolution] = useState('800x480')
  const [displayName, setDisplayName] = useState('')
  const [orientation, setOrientation] = useState<'landscape' | 'portrait'>('landscape')
  const [color, setColor] = useState(COLORS[0])
  const [probing, setProbing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  // Discovery & setup state
  const [scanning, setScanning] = useState(false)
  const [showSubnetScan, setShowSubnetScan] = useState(false)
  const [subnet, setSubnet] = useState('192.168.1.0/24')
  const [scanPort, setScanPort] = useState('5000')
  const [scanError, setScanError] = useState<string | null>(null)
  const [adoptingKey, setAdoptingKey] = useState<string | null>(null)
  const [wizard, setWizard] = useState(() => !!localStorage.getItem('pi-setup-id'))

  const discoverQuery = useQuery({
    queryKey: ['discovered-nodes'],
    queryFn: () => api.discoverNodes(),
    refetchInterval: 10_000,
    enabled: !devices.some(d => d.id === activeNodeId),
  })

  const activeDevice = activeNodeId !== null ? devices.find((d) => d.id === activeNodeId) : null
  if (activeDevice) {
    return (
      <NodeControlPanel
        device={activeDevice}
        onChooseContent={onChooseContent}
        onViewSchedule={onViewSchedule}
        onBack={() => {
          setActiveNodeId(null)
          requestAnimationFrame(() => window.scrollTo(0, scroll.current))
        }}
        onChanged={onChanged}
      />
    )
  }

  const discoveredNodes = discoverQuery.data?.nodes ?? []
  const pendingNodes = discoveredNodes.filter((n) => !n.adopted)

  async function handleScan(useSubnet = false) {
    setScanning(true)
    setScanError(null)
    try {
      const res = await api.discoverNodes({
        scan: true,
        subnet: useSubnet ? subnet.trim() : undefined,
        port: useSubnet ? Number(scanPort) || 5000 : undefined,
      })
      if (res.error) setScanError(res.error)
      queryClient.setQueryData(['discovered-nodes'], res)
    } catch (err) {
      setScanError((err as Error).message)
    } finally {
      setScanning(false)
    }
  }

  async function handleAdopt(node: DiscoveredNode) {
    setAdoptingKey(node.key)
    setScanError(null)
    try {
      const res = await api.adoptNode({
        key: node.key,
        address: node.address,
        friendly_name: node.friendly_name,
      })
      onChanged()
      queryClient.invalidateQueries({ queryKey: ['discovered-nodes'] })
      manage(res.device.id)
    } catch (err) {
      setScanError((err as Error).message)
    } finally {
      setAdoptingKey(null)
    }
  }

  async function handleProbe() {
    if (!address.trim()) return
    setProbing(true)
    setMsg(null)
    try {
      const res = await api.probeDevice(address.trim(), apiToken.trim() || undefined)
      if (res.info) {
        setDisplayName(res.info.display_name)
        setResolution(res.info.resolution)
        if (res.info.orientation) setOrientation(res.info.orientation)
        if (!friendlyName.trim() && res.info.hostname) {
          setFriendlyName(res.info.hostname)
        }
        setMsg(
          `Detected: ${res.info.display_name} (${res.info.resolution})${
            res.info.node_version ? ` · inky-node ${res.info.node_version}` : ''
          }`,
        )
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
      const res = await api.createDevice({
        friendly_name: friendlyName,
        address,
        api_token: apiToken.trim() || undefined,
        resolution,
        display_name: displayName || 'E-Ink Display',
        orientation,
        color,
      })
      setFriendlyName('')
      setAddress('')
      setApiToken('')
      setDisplayName('')
      onChanged()
      manage(res.device.id)
    } catch (err) {
      setMsg((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  async function handleTest(id: number) {
    try {
      const result = await api.testDevice(id)
      if (result.online) feedback.success('Display online')
      else feedback.failure('Display offline')
      onChanged()
    } catch (error) { feedback.failure(error) }
  }

  function handleDelete(device: Device) {
    ask({
      question: 'Remove “' + device.friendly_name + '” from InkyDocker?',
      action: 'Remove display', destructive: true,
      proceed: async () => {
        try {
          await api.deleteDevice(device.id)
          onChanged()
          feedback.success('Display removed')
        } catch (error) { feedback.failure(error) }
      },
    })
  }

  return (
    <div className="space-y-6">
      {dialog}
      {feedback.message}
      <section className="rounded-2xl border border-stone-200 bg-surface p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold sm:text-3xl">Your displays</h1>
            <p className="mt-1 text-sm text-stone-500">Set up a Pi over Wi-Fi and manage it here.</p>
          </div>
          {!wizard && <button type="button" onClick={() => setWizard(true)}
            className="inline-flex items-center gap-2 rounded-xl bg-action px-4 py-2.5 text-sm font-medium text-on-action hover:bg-action-hover">
            <Plus className="h-4 w-4" /> Add Display
          </button>}
        </div>
        {wizard && <PiWizard onClose={() => setWizard(false)} onDone={(id) => {
          onChanged()
          manage(id)
          setWizard(false)
        }} />}
      </section>

      <details className="rounded-2xl border border-stone-200 bg-surface p-4">
        <summary className="cursor-pointer text-sm font-medium text-stone-600">Find an already installed display</summary>
        <div className="mt-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => handleScan(false)}
              disabled={scanning}
              className="flex items-center gap-1.5 rounded-xl bg-action px-3.5 py-2 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
            >
              <Radar className={`h-3.5 w-3.5 ${scanning ? 'animate-spin' : ''}`} />
              {scanning ? 'Scanning…' : 'Scan Network'}
            </button>

            <button
              type="button"
              onClick={() => setShowSubnetScan((v) => !v)}
              className="flex items-center gap-1 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100"
            >
              Subnet Scan
              {showSubnetScan ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
            </button>

          </div>
        </div>

        {/* Optional Subnet Scanner (great for Docker bridge mode) */}
        {showSubnetScan && (
          <div className="mt-4 flex flex-wrap items-end gap-2 rounded-xl border border-stone-200 bg-stone-50 p-3.5">
            <div className="min-w-[180px] flex-1">
              <label className="mb-1 block text-[11px] font-medium text-stone-600">
                LAN Subnet (CIDR, up to /24)
              </label>
              <input
                type="text"
                value={subnet}
                onChange={(e) => setSubnet(e.target.value)}
                placeholder="192.168.1.0/24"
                className="w-full rounded-lg border border-stone-300 bg-surface px-2.5 py-1.5 text-xs focus:border-action focus:outline-none"
              />
            </div>
            <div className="w-24">
              <label className="mb-1 block text-[11px] font-medium text-stone-600">Port</label>
              <input
                type="text"
                value={scanPort}
                onChange={(e) => setScanPort(e.target.value)}
                placeholder="5000"
                className="w-full rounded-lg border border-stone-300 bg-surface px-2.5 py-1.5 text-xs focus:border-action focus:outline-none"
              />
            </div>
            <button
              type="button"
              disabled={scanning}
              onClick={() => handleScan(true)}
              className="rounded-lg bg-action px-3.5 py-1.5 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
            >
              {scanning ? 'Probing…' : 'Probe Subnet'}
            </button>
          </div>
        )}

        {scanError && (
          <div className="mt-3 rounded-xl bg-red-50 px-3.5 py-2 text-xs text-red-700">
            {scanError}
          </div>
        )}

        {/* Discovered Pending Nodes */}
        {pendingNodes.length > 0 && (
          <div className="mt-4 space-y-2">
            <p className="text-xs font-medium text-stone-600">
              Ready to Connect ({pendingNodes.length})
            </p>
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {pendingNodes.map((node) => (
                <div
                  key={node.key}
                  className="flex items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50/50 px-3.5 py-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-semibold text-stone-900">
                        {node.friendly_name}
                      </span>
                      <span className="rounded-full bg-surface px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-emerald-700 border border-emerald-200">
                        {node.source}
                      </span>
                    </div>
                    <p className="truncate text-xs text-stone-500">
                      {node.address} · {node.display_name} · {node.resolution}
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={adoptingKey === node.key}
                    onClick={() => handleAdopt(node)}
                    className="shrink-0 rounded-xl bg-action px-3 py-1.5 text-xs font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
                  >
                    {adoptingKey === node.key ? 'Connecting…' : 'Connect'}
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </details>

      {/* Connected displays */}
      <div className="space-y-5">
        {/* Connected Displays List */}
        <div className="space-y-3">
          <h2 className="text-base font-semibold text-stone-900">
            Displays ({devices.length})
          </h2>
          {devices.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-stone-300 bg-surface py-16 text-center text-sm text-stone-500">
              No displays yet. Choose Add Display to connect your first Pi.
            </div>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              {devices.map((d) => (
                <div
                  key={d.id}
                  onClick={() => manage(d.id)}
                  className="group flex min-w-0 cursor-pointer flex-col gap-4 rounded-2xl border border-stone-200 bg-surface p-4 transition hover:border-action/60"
                >
                  <div className="flex items-center gap-3">
                    <div className="w-1/4 max-w-28 shrink-0"><DisplayFrame device={d} compact /></div>
                    <div className="min-w-0 [overflow-wrap:anywhere]">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="size-2 rounded-full" style={{ backgroundColor: d.color }} />
                        <h3 className="text-base font-semibold group-hover:text-action">
                          {d.friendly_name}
                        </h3>
                        <Connection device={d} />
                        <DeliveryStatus status={d.delivery_status} />
                        {d.node_version && (
                          <span className="rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-500">
                            {d.node_version}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-xs leading-5 text-stone-500">
                        {d.display_name} · {d.resolution} · {d.orientation}<br />{d.address}
                      </p>
                    </div>
                  </div>

                  <div
                    className="mt-auto flex flex-wrap items-center gap-2 border-t border-stone-200 pt-3"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button type="button" onClick={() => onChooseContent(d.id)}
                      className="inline-flex min-h-10 items-center gap-1.5 rounded-lg bg-action px-3 text-sm font-medium text-on-action hover:bg-action-hover">
                      <Images className="size-4" /> Choose content
                    </button>
                    <button type="button" onClick={() => onViewSchedule(d.id)}
                      className="mr-auto inline-flex min-h-10 items-center gap-1.5 rounded-lg bg-tint px-3 text-sm font-medium text-action">
                      <CalendarDays className="size-4" /> Schedule
                    </button>
                    <button
                      type="button"
                      onClick={() => manage(d.id)}
                      className="flex min-h-10 items-center gap-1.5 rounded-lg px-2 text-sm font-medium text-stone-700 hover:bg-stone-100"
                    >
                      <Sliders className="h-3.5 w-3.5" />
                      Manage
                    </button>
                    <button
                      type="button"
                      onClick={() => handleTest(d.id)}
                      aria-label={'Check connection for ' + d.friendly_name} title="Check connection"
                      className="gallery-action"
                    >
                      <RefreshCw className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(d)}
                      aria-label={'Remove display ' + d.friendly_name} title="Remove display"
                      className="gallery-action hover:bg-red-50 hover:text-red-600"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Manual Add Display Form */}
        <details className="rounded-2xl border border-stone-200 bg-surface p-4">
          <summary className="cursor-pointer text-sm font-medium text-stone-600">Advanced · Connect by address</summary>
          <p className="mb-4 text-xs text-stone-500">
            Enter an <code className="rounded bg-stone-100 px-1">inky-node</code> IP/hostname and
            click Detect.
          </p>

          {msg && (
            <div className="mb-4 rounded-xl bg-stone-100 px-3.5 py-2 text-xs text-stone-700">
              {msg}
            </div>
          )}

          <form onSubmit={handleAdd} className="space-y-3.5">
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Display address</label>
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  required
                  value={address}
                  onChange={(e) => setAddress(e.target.value)}
                  placeholder="192.168.1.50:5000"
                  className="flex-1 rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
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

            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Friendly Name</label>
              <input
                type="text"
                required
                value={friendlyName}
                onChange={(e) => setFriendlyName(e.target.value)}
                placeholder="Living Room Frame"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">
                API Token <span className="text-stone-400">(optional)</span>
              </label>
              <input
                type="password"
                value={apiToken}
                onChange={(e) => setApiToken(e.target.value)}
                placeholder="If token auth is enabled on display"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
              />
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
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600">Orientation</label>
                <select
                  value={orientation}
                  onChange={(e) => setOrientation(e.target.value as 'landscape' | 'portrait')}
                  className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-action focus:outline-none"
                >
                  <option value="landscape">Landscape</option>
                  <option value="portrait">Portrait</option>
                </select>
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600">Badge Color</label>
              <div className="flex flex-wrap gap-2">
                {COLORS.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setColor(c)}
                    aria-label={'Badge color ' + c} aria-pressed={color === c}
                    className={`h-7 w-7 rounded-full ${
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
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-action px-4 py-2.5 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50"
            >
              <Plus className="h-4 w-4" />
              {saving ? 'Connecting…' : 'Connect & open display'}
            </button>
          </form>
        </details>
      </div>
    </div>
  )
}
