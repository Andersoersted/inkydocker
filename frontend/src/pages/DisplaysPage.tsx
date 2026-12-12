import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  KeyRound,
  Monitor,
  Plus,
  Radar,
  RefreshCw,
  Search,
  Sliders,
  Terminal,
  Trash2,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { api, type Device, type DiscoveredNode, type PiSetupFormat } from '../api/client'
import { NodeControlPanel } from '../components/NodeControlPanel'

interface DisplaysPageProps {
  devices: Device[]
  onChanged: () => void
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6']

export function DisplaysPage({ devices, onChanged }: DisplaysPageProps) {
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
  const [showSetupGuide, setShowSetupGuide] = useState(false)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)
  const [hubUrlDraft, setHubUrlDraft] = useState('')
  const [editingHubUrl, setEditingHubUrl] = useState(false)
  const [sdNodeName, setSdNodeName] = useState('')
  const [sdWifiSsid, setSdWifiSsid] = useState('')
  const [sdWifiPass, setSdWifiPass] = useState('')
  const [sdWifiCountry, setSdWifiCountry] = useState('DK')
  const [sdManageUpdates, setSdManageUpdates] = useState(false)
  const [downloadingFmt, setDownloadingFmt] = useState<PiSetupFormat | null>(null)

  const discoverQuery = useQuery({
    queryKey: ['discovered-nodes'],
    queryFn: () => api.discoverNodes(),
    refetchInterval: 10_000,
    enabled: activeNodeId === null,
  })

  const setupQuery = useQuery({
    queryKey: ['node-setup-info'],
    queryFn: () => api.getSetupInfo(),
    enabled: showSetupGuide,
  })

  const activeDevice = activeNodeId !== null ? devices.find((d) => d.id === activeNodeId) : null
  if (activeDevice) {
    return (
      <NodeControlPanel
        device={activeDevice}
        onBack={() => setActiveNodeId(null)}
        onChanged={onChanged}
      />
    )
  }

  const discoveredNodes = discoverQuery.data?.nodes ?? []
  const pendingNodes = discoveredNodes.filter((n) => !n.adopted)

  async function copyText(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedKey(key)
      setTimeout(() => setCopiedKey(null), 1800)
    } catch {
      // Fallback ignored
    }
  }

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
      setActiveNodeId(res.device.id)
    } catch (err) {
      setScanError((err as Error).message)
    } finally {
      setAdoptingKey(null)
    }
  }

  async function handleRotateToken() {
    if (!confirm('Rotate the Hub pairing token? Existing paired nodes stay connected.')) return
    await api.rotatePairingToken()
    setupQuery.refetch()
  }

  async function handleSaveHubUrl() {
    try {
      await api.updateSettings({ hub_url: hubUrlDraft.trim() })
      setScanError(null)
      setEditingHubUrl(false)
      setupQuery.refetch()
    } catch (err) {
      setScanError((err as Error).message)
    }
  }

  async function handleDownloadSetup(format: PiSetupFormat) {
    setDownloadingFmt(format)
    setScanError(null)
    try {
      await api.downloadSetupBundle({
        format,
        friendly_name: sdNodeName.trim() || undefined,
        wifi_ssid: format === 'env' ? undefined : sdWifiSsid || undefined,
        wifi_password: format === 'env' ? undefined : sdWifiPass || undefined,
        wifi_country: sdWifiCountry.trim() || 'DK',
        auto_adopt: true,
        disable_unattended_updates: format !== 'env' && sdManageUpdates,
      })
    } catch (err) {
      setScanError((err as Error).message)
    } finally {
      setDownloadingFmt(null)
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
      setActiveNodeId(res.device.id)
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

  async function handleDelete(device: Device) {
    if (!confirm(`Remove display "${device.friendly_name}"?`)) return
    await api.deleteDevice(device.id)
    onChanged()
  }

  return (
    <div className="space-y-6">
      {/* Auto-Discovery & Quick Node Setup Banner */}
      <div className="rounded-2xl border border-stone-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-stone-900">
              <Radar className="h-4 w-4 text-stone-600" />
              Discover &amp; Connect Inky Nodes
            </h2>
            <p className="mt-0.5 text-xs text-stone-500">
              Nodes running <code className="rounded bg-stone-100 px-1">inky-node</code> appear
              automatically via mDNS or Hub self-registration. Click a node to connect and control it.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => handleScan(false)}
              disabled={scanning}
              className="flex items-center gap-1.5 rounded-xl bg-stone-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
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

            <button
              type="button"
              onClick={() => setShowSetupGuide((v) => !v)}
              className="flex items-center gap-1.5 rounded-xl border border-stone-200 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100"
            >
              <Terminal className="h-3.5 w-3.5" />
              New Pi Setup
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
                className="w-full rounded-lg border border-stone-300 bg-white px-2.5 py-1.5 text-xs focus:border-stone-900 focus:outline-none"
              />
            </div>
            <div className="w-24">
              <label className="mb-1 block text-[11px] font-medium text-stone-600">Port</label>
              <input
                type="text"
                value={scanPort}
                onChange={(e) => setScanPort(e.target.value)}
                placeholder="5000"
                className="w-full rounded-lg border border-stone-300 bg-white px-2.5 py-1.5 text-xs focus:border-stone-900 focus:outline-none"
              />
            </div>
            <button
              type="button"
              disabled={scanning}
              onClick={() => handleScan(true)}
              className="rounded-lg bg-stone-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
            >
              {scanning ? 'Probing…' : 'Probe Subnet'}
            </button>
          </div>
        )}

        {/* Quick Setup Guide for Raspberry Pi */}
        {showSetupGuide && (
          <div className="mt-4 space-y-3 rounded-xl border border-stone-200 bg-stone-50 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-stone-800">
                <KeyRound className="h-3.5 w-3.5 text-stone-500" />
                Connect a fresh Raspberry Pi to this InkyDocker Hub
              </div>
              <button
                type="button"
                onClick={handleRotateToken}
                className="text-[11px] font-medium text-stone-500 hover:text-stone-900"
              >
                Rotate Pairing Token
              </button>
            </div>

            {setupQuery.isLoading ? (
              <div className="text-xs text-stone-500">Loading setup details…</div>
            ) : setupQuery.isError ? (
              <p className="text-xs text-red-700">{setupQuery.error.message}</p>
            ) : setupQuery.data ? (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-medium text-stone-600">Hub URL:</span>
                  {editingHubUrl ? (
                    <>
                      <input
                        type="text"
                        value={hubUrlDraft}
                        onChange={(e) => setHubUrlDraft(e.target.value)}
                        placeholder="http://192.168.1.10:5001"
                        className="rounded-lg border border-stone-300 bg-white px-2 py-1 text-xs"
                      />
                      <button
                        type="button"
                        onClick={handleSaveHubUrl}
                        className="rounded-lg bg-stone-900 px-2.5 py-1 text-xs text-white"
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingHubUrl(false)}
                        className="text-xs text-stone-500"
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <>
                      <code className="rounded bg-white px-2 py-0.5 font-mono text-stone-800 border border-stone-200">
                        {setupQuery.data.hub_url}
                      </code>
                      <button
                        type="button"
                        onClick={() => {
                          setHubUrlDraft(setupQuery.data?.hub_url ?? '')
                          setEditingHubUrl(true)
                        }}
                        className="text-[11px] text-stone-500 underline hover:text-stone-900"
                      >
                        Override
                      </button>
                    </>
                  )}
                </div>

                <div className="space-y-4 rounded-xl border border-stone-200 bg-white p-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1">
                      <p className="text-sm font-semibold text-stone-900">Set up an SD card</p>
                      <p className="text-xs text-stone-600">
                        Raspberry Pi OS Lite · 64-bit · Pimoroni Inky {setupQuery.data.inky_version}
                      </p>
                    </div>
                    {setupQuery.data.pi_image && (
                      <a
                        href={`/api/v1/devices/setup-image/${setupQuery.data.pi_image.name}`}
                        download={setupQuery.data.pi_image.name}
                        className="inline-flex items-center gap-2 rounded-xl bg-stone-900 px-4 py-2.5 text-xs font-medium text-white hover:bg-stone-800"
                      >
                        <Download className="h-4 w-4" />
                        Download SD image · {Math.ceil(setupQuery.data.pi_image.size / 1000000)} MB
                      </a>
                    )}
                  </div>
                  <ol className="ml-4 list-decimal space-y-1.5 text-xs leading-relaxed text-stone-600">
                    <li>
                      {setupQuery.data.pi_image
                        ? <>Flash the .img.xz file with <strong>Use custom</strong> in Raspberry Pi Imager. You can also use a fresh Raspberry Pi OS Lite (Trixie) card.</>
                        : <>Flash Raspberry Pi OS Lite (Trixie) with Raspberry Pi Imager.</>}
                    </li>
                    <li>Use Ethernet or enter Wi-Fi details below. Download <strong>vendor-data</strong> and copy it to the card’s <strong>bootfs</strong> drive, replacing the included file. Keep the filename exactly as shown, without .txt.</li>
                    <li>Power on and keep the Pi online while it installs the driver and reboots. If the hub requires a separate login, add the Pi by its LAN address.</li>
                  </ol>
                  {setupQuery.data.pi_image && (
                    <details className="text-[11px] text-stone-500">
                      <summary className="cursor-pointer">Verify download · SHA-256</summary>
                      <code className="mt-1 block break-all select-all">{setupQuery.data.pi_image.sha256}</code>
                    </details>
                  )}
                  <div className="grid gap-3 border-t border-stone-100 pt-4 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_1fr_5rem]">
                    <label className="min-w-0 text-xs font-medium text-stone-700">
                      Display name
                      <input
                        type="text"
                        value={sdNodeName}
                        onChange={(e) => setSdNodeName(e.target.value)}
                        placeholder="Living Room"
                        className="mt-1.5 block w-full rounded-lg border border-stone-300 bg-white px-2.5 py-2 text-xs"
                      />
                    </label>
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-stone-600">
                        Wi-Fi SSID
                      </label>
                      <input
                        type="text"
                        value={sdWifiSsid}
                        onChange={(e) => setSdWifiSsid(e.target.value)}
                        placeholder="Optional for Ethernet"
                        className="w-full rounded-lg border border-stone-300 px-2.5 py-2 text-xs focus:border-stone-900 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-stone-600">
                        Wi-Fi Password
                      </label>
                      <input
                        type="password"
                        value={sdWifiPass}
                        onChange={(e) => setSdWifiPass(e.target.value)}
                        placeholder="••••••••"
                        className="w-full rounded-lg border border-stone-300 px-2.5 py-2 text-xs focus:border-stone-900 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-stone-600">
                        Country
                      </label>
                      <input
                        type="text"
                        maxLength={2}
                        value={sdWifiCountry}
                        onChange={(e) => setSdWifiCountry(e.target.value.toUpperCase())}
                        placeholder="DK"
                        className="w-full rounded-lg border border-stone-300 px-2.5 py-2 text-xs uppercase focus:border-stone-900 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      disabled={downloadingFmt !== null}
                      onClick={() => handleDownloadSetup('cloud-init')}
                      className="flex items-center gap-1.5 rounded-lg bg-stone-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-stone-800 disabled:opacity-50"
                    >
                      <Download className="h-3.5 w-3.5" />
                      {downloadingFmt === 'cloud-init' ? 'Generating…' : 'Download vendor-data'}
                    </button>
                    <p className="min-w-40 flex-1 text-[11px] text-stone-500">
                      Keep this file private. It contains the pairing token and any Wi-Fi details you entered.
                    </p>
                  </div>
                  <details className="border-t border-stone-100 pt-3">
                    <summary className="cursor-pointer text-xs font-medium text-stone-800">
                      Other installation options
                    </summary>
                    <p className="mt-2 text-xs leading-relaxed text-stone-600">
                      For a running Pi, use <code>sudo bash firstrun.sh</code>. For an installed node, copy <code>inky-node.env</code> to bootfs to pair on the next boot. The .env file only changes pairing.
                    </p>
                    <label className="my-3 flex items-center gap-2 text-xs text-stone-600">
                      <input
                        type="checkbox"
                        checked={sdManageUpdates}
                        onChange={(e) => setSdManageUpdates(e.target.checked)}
                        className="rounded border-stone-300"
                      />
                      Disable automatic OS updates when installing via vendor-data or firstrun.sh
                    </label>

                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        disabled={downloadingFmt !== null}
                        onClick={() => handleDownloadSetup('firstrun')}
                        className="flex items-center gap-1.5 rounded-xl border border-stone-300 bg-white px-3.5 py-2 text-xs font-medium text-stone-800 hover:bg-stone-50 disabled:opacity-50"
                      >
                        <Download className="h-3.5 w-3.5" />
                        {downloadingFmt === 'firstrun' ? 'Generating…' : 'Download firstrun.sh'}
                      </button>
                      <button
                        type="button"
                        disabled={downloadingFmt !== null}
                        onClick={() => handleDownloadSetup('env')}
                        className="flex items-center gap-1.5 rounded-xl border border-stone-300 bg-white px-3.5 py-2 text-xs font-medium text-stone-800 hover:bg-stone-50 disabled:opacity-50"
                      >
                        <Download className="h-3.5 w-3.5" />
                        {downloadingFmt === 'env' ? 'Generating…' : 'Download inky-node.env'}
                      </button>
                    </div>
                  </details>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-stone-600">
                    <span>Or run on an existing Raspberry Pi via SSH</span>
                    <button
                      type="button"
                      onClick={() => copyText('cmd', setupQuery.data!.install_command)}
                      className="flex items-center gap-1 text-stone-600 hover:text-stone-900"
                    >
                      {copiedKey === 'cmd' ? (
                        <Check className="h-3 w-3 text-emerald-600" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      {copiedKey === 'cmd' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <pre className="overflow-x-auto rounded-lg bg-stone-900 p-3 font-mono text-[11px] text-stone-100">
                    {setupQuery.data.install_command}
                  </pre>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-stone-600">
                    <span>Or add to your inky-node .env file</span>
                    <button
                      type="button"
                      onClick={() => copyText('env', setupQuery.data!.env_snippet)}
                      className="flex items-center gap-1 text-stone-600 hover:text-stone-900"
                    >
                      {copiedKey === 'env' ? (
                        <Check className="h-3 w-3 text-emerald-600" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      {copiedKey === 'env' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <pre className="overflow-x-auto rounded-lg bg-stone-900 p-3 font-mono text-[11px] text-stone-100">
                    {setupQuery.data.env_snippet}
                  </pre>
                </div>
              </div>
            ) : null}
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
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-emerald-700 border border-emerald-200">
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
                    className="shrink-0 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    {adoptingKey === node.key ? 'Connecting…' : 'Connect'}
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Main Grid: Configured Displays + Manual Connect */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Connected Displays List */}
        <div className="space-y-3 lg:col-span-2">
          <h2 className="text-base font-semibold text-stone-900">
            Connected Displays ({devices.length})
          </h2>
          {devices.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-stone-300 bg-white py-16 text-center text-sm text-stone-500">
              No displays connected yet. Scan your network, paste the New Pi Setup command, or add an
              IP manually.
            </div>
          ) : (
            devices.map((d) => (
              <div
                key={d.id}
                onClick={() => setActiveNodeId(d.id)}
                className="group flex cursor-pointer flex-wrap items-center justify-between gap-4 rounded-2xl border border-stone-200 bg-white p-4 transition hover:border-stone-400 hover:shadow-sm"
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
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-semibold text-stone-900 group-hover:underline">
                        {d.friendly_name}
                      </h3>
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
                      {d.node_version && (
                        <span className="rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-500">
                          v{d.node_version}
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-xs text-stone-500">
                      {d.address} · {d.display_name} · {d.resolution} · {d.orientation}
                    </p>
                  </div>
                </div>

                <div
                  className="flex items-center gap-2"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    onClick={() => setActiveNodeId(d.id)}
                    className="flex items-center gap-1.5 rounded-xl bg-stone-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-stone-800"
                  >
                    <Sliders className="h-3.5 w-3.5" />
                    Control Node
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

        {/* Manual Add Display Form */}
        <div className="rounded-2xl border border-stone-200 bg-white p-6 h-fit">
          <h2 className="mb-1 text-base font-semibold text-stone-900">Connect by Address</h2>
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
              <label className="mb-1 block text-xs font-medium text-stone-600">
                API Token <span className="text-stone-400">(optional)</span>
              </label>
              <input
                type="password"
                value={apiToken}
                onChange={(e) => setApiToken(e.target.value)}
                placeholder="If token auth is enabled on node"
                className="w-full rounded-xl border border-stone-300 px-3 py-2 text-sm focus:border-stone-900 focus:outline-none"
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
              {saving ? 'Connecting…' : 'Connect & Open Node'}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
