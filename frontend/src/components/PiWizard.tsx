import { useConfirmation } from './Dialog'
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight, Check, CircleCheck, Copy, ExternalLink, LoaderCircle, LockKeyhole, X } from 'lucide-react'
import { api, type PiIdentity } from '../api/client'

const field = 'mt-1.5 block w-full min-w-0 rounded-xl border border-stone-300 bg-surface px-3 py-2.5 text-sm font-normal text-stone-900 outline-none focus:border-stone-700 focus:ring-2 focus:ring-stone-100'
const primary = 'inline-flex items-center justify-center gap-2 rounded-xl bg-action px-4 py-2.5 text-sm font-medium text-on-action hover:bg-action-hover disabled:opacity-50'
const storageKey = 'pi-setup-id'
const phases = [
  ['waiting', 'Waiting for the Pi'],
  ['installing', 'Installing the display software'],
  ['rebooting', 'Restarting the Pi'],
  ['detecting', 'Detecting the display'],
  ['connecting', 'Connecting to the hub'],
  ['ready', 'Connected to InkyDocker'],
]

export function PiWizard({ onClose, onDone }: { onClose: () => void; onDone: (id: number) => void }) {
  const { ask, dialog } = useConfirmation()
  const [name, setName] = useState('')
  const [host, setHost] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [url, setUrl] = useState<string>()
  const [identity, setIdentity] = useState<PiIdentity>()
  const [job, setJob] = useState(() => localStorage.getItem(storageKey) || '')
  const [command, setCommand] = useState('')
  const [copied, setCopied] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const defaults = useQuery({ queryKey: ['pi-defaults'], queryFn: api.piDefaults })
  const hub = url ?? (defaults.data?.hub_url || window.location.origin)
  const status = useQuery({
    queryKey: ['pi-setup', job], queryFn: () => api.setupStatus(job), enabled: !!job, retry: 1,
    refetchInterval: q => ['ready', 'expired'].includes(q.state.data?.phase || '') ? false : 3000,
  })
  const phase = status.data?.phase || 'waiting'
  const device = phase === 'ready' ? status.data?.device : null
  const index = phases.findIndex(([id]) => id === phase)
  const problem = phase === 'install_error' ? 'Installation stopped. Check internet access and free space, then start again.'
    : phase === 'display_error' ? 'The display did not start. Power off, check the panel connection, then power on again.'
    : phase === 'expired' ? 'This setup expired. Start again for a new one-time key.' : ''
  const localOnly = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname)
  const safeLogin = window.location.protocol === 'https:' || localOnly

  async function run(task: () => Promise<void>) {
    setBusy(true)
    setError('')
    try { await task() }
    catch (e) { setError((e as Error).message) }
    finally { setBusy(false) }
  }

  async function start(method: 'ssh' | 'command') {
    const payload = { name: name.trim(), hub_url: hub.trim(), method }
    const credentials = method === 'ssh'
      ? { host: identity?.address, fingerprint: identity?.fingerprint, username, password } : {}
    setPassword('')
    if (method === 'ssh' && !safeLogin) throw new Error('Open the hub over HTTPS for SSH installation.')
    const result = await api.setupPi({ ...payload, ...credentials })
    localStorage.setItem(storageKey, result.id)
    setCommand(result.command || '')
    setJob(result.id)
  }

  function finish() {
    localStorage.removeItem(storageKey)
    if (device) onDone(device.id)
    else onClose()
  }

  return <div className="mt-5 space-y-5 border-t border-stone-100 pt-5">
    {dialog}
    <div className="flex items-center justify-between gap-3">
      <div>
        <p className="text-xs font-medium text-stone-500">Add Display · Step {job ? 3 : identity ? 2 : 1} of 3</p>
        <h3 className="mt-1 text-lg font-semibold tracking-tight text-stone-900">
          {job ? (device ? 'Your display is ready' : 'Setting up your display') : identity ? 'Sign in to your Pi' : 'Find your Raspberry Pi'}
        </h3>
      </div>
      <button type="button" className="rounded-full p-2 text-stone-500 hover:bg-stone-100" disabled={busy}
        aria-label="Close setup" onClick={device ? finish : onClose}><X className="h-4 w-4" /></button>
    </div>

    {job ? <>
      {command && phase === 'waiting' && <div className="space-y-2 rounded-xl bg-stone-50 p-4 text-sm">
        <p>Sign in to your Pi through SSH and run this command once. Keep it private.</p>
        <pre className="overflow-x-auto rounded-lg bg-stone-900 p-3 text-xs text-stone-50">{command}</pre>
        <button className={primary} onClick={() => run(async () => {
          await navigator.clipboard.writeText(command)
          setCopied(true)
        })}><Copy className="h-4 w-4" /> {copied ? 'Copied' : 'Copy command'}</button>
      </div>}
      <div className="grid gap-4 sm:grid-cols-2" aria-live="polite">
        <div className="rounded-xl bg-stone-50 p-4">
          <p className="mb-3 font-semibold">{status.data?.name || name}</p>
          <ol className="space-y-2 text-sm">
            {phases.map(([id, label], i) => <li key={id}
              className={`flex items-center gap-2 ${i > index ? 'text-stone-400' : 'text-stone-800'}`}>
              {i < index || device ? <CircleCheck className="h-4 w-4 text-emerald-700" />
                : i === index ? <LoaderCircle className="h-4 w-4 animate-spin" />
                : <span className="h-4 w-4 rounded-full border border-stone-300" />}
              {label}
            </li>)}
          </ol>
        </div>
        <div className="space-y-3 self-center text-sm text-stone-600">
          {device ? <>
            <p className="font-medium text-emerald-800">{device.display_name} · {device.resolution}</p>
            <p>Choose a photo from the Library or open the display to send one now.</p>
            <button className={primary} onClick={finish}>Manage display <ArrowRight className="h-4 w-4" /></button>
          </> : <>
            <p>{problem || 'Leave the Pi powered on. Setup can take several minutes and includes one restart. The screen may flash during its first refresh.'}</p>
            {phase === 'waiting' && <p>If nothing changes, check that the Pi can reach the hub address on your network.</p>}
            {phase === 'connecting' && <p>The Pi has paired. Waiting for the live connection to open.</p>}
            {status.isError && <p role="alert">{status.error.message}</p>}
            <button disabled={busy} className="text-xs font-medium underline" onClick={() => ask({
              question: 'Cancel pairing for ' + (status.data?.name || name || 'this Pi') + '?',
              detail: 'An installation already running on the Pi will continue.',
              action: 'Cancel pairing', cancelLabel: 'Keep pairing', destructive: true,
              proceed: () => run(async () => {
                await api.revokeSetup(job)
                localStorage.removeItem(storageKey)
                setIdentity(undefined)
                setCommand('')
                setJob('')
              }),
            })}>Start over</button>
          </>}
        </div>
      </div>
    </> : <form className="space-y-4" onSubmit={e => {
      e.preventDefault()
      run(async () => {
        if (identity) await start('ssh')
        else setIdentity(await api.identifyPi(host.trim()))
      })
    }}>
      {!identity ? <>
        <div className="rounded-xl bg-stone-50 p-4 text-sm leading-relaxed text-stone-600">
          <p className="font-semibold text-stone-900">Before you connect</p>
          <ol className="ml-4 mt-2 list-decimal space-y-1">
            <li>In <a className="underline" href="https://www.raspberrypi.com/software/" target="_blank" rel="noreferrer">Raspberry Pi Imager</a>, choose Raspberry Pi OS Lite. We recommend 64-bit for the Zero 2 W. The original Zero W needs 32-bit.</li>
            <li>Set a hostname, username, password and Wi-Fi. Under Remote Access, enable SSH with password authentication.</li>
            <li>Write the card, insert it into the Pi and power on. Give it a few minutes to join Wi-Fi.</li>
          </ol>
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="text-sm font-medium">Display name
            <input className={field} required maxLength={80} placeholder="Living room" value={name} onChange={e => setName(e.target.value)} />
          </label>
          <label className="text-sm font-medium">Pi address
            <input className={field} required placeholder="frame.local or 192.168.1.42" value={host} onChange={e => setHost(e.target.value)} />
            <span className="mt-1 block text-xs font-normal text-stone-500">Use the hostname followed by .local or the IP from your router.</span>
          </label>
        </div>
      </> : <>
        <div className="space-y-1 rounded-xl bg-stone-50 p-4 text-sm">
          <p className="flex items-center gap-2 font-semibold"><Check className="h-4 w-4 text-emerald-700" />{name} · {identity.address}</p>
          <p className="text-stone-600">Check this is your Pi before trusting it. Setup installs the display software and restarts the Pi.</p>
          <p className="break-all font-mono text-xs text-stone-500">{identity.algorithm} · {identity.fingerprint}</p>
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="text-sm font-medium">Pi username
            <input className={field} autoComplete="off" required value={username} onChange={e => setUsername(e.target.value)} />
          </label>
          <label className="text-sm font-medium">Pi password
            <input className={field} autoComplete="off" required type="password" value={password} onChange={e => setPassword(e.target.value)} />
          </label>
        </div>
        <p className="flex gap-2 text-xs text-stone-500"><LockKeyhole className="h-4 w-4 shrink-0" />
          Use the login you set in Imager. InkyDocker uses it for this installation only.</p>
      </>}
      <div className="flex flex-wrap items-center gap-4">
        <button className={primary} disabled={busy || !safeLogin || !name.trim()}>
          {busy ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
          {identity ? 'Trust Pi and install' : 'Find my Pi'}
        </button>
        {identity && <button type="button" className="text-sm" disabled={busy}
          onClick={() => { setPassword(''); setIdentity(undefined); setError('') }}>Back</button>}
      </div>
      {!safeLogin && <p className="text-sm text-amber-800">Use HTTPS to sign in, or choose the command option below.</p>}
      <details open={!!error || !safeLogin || localOnly} className="border-t border-stone-100 pt-3 text-sm text-stone-600">
        <summary className="cursor-pointer font-medium">Hub address and manual SSH option</summary>
        <label className="mt-3 block max-w-lg">Hub address reachable from the Pi
          <input type="url" required className={field} value={hub} onChange={e => setUrl(e.target.value)} />
        </label>
        <p className="my-2 text-xs leading-relaxed">Use the HTTPS address your Pi can reach. If the hub cannot reach your home Wi-Fi, enter a display name and run the setup command from your SSH session.</p>
        <button type="button" className="rounded-lg border border-stone-300 px-3 py-2 text-xs font-medium"
          disabled={busy || !name.trim()} onClick={() => run(() => start('command'))}>Get setup command</button>
      </details>
    </form>}
    {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
    <a className="inline-flex items-center gap-1 text-xs text-stone-500 underline" target="_blank" rel="noreferrer"
      href="https://github.com/Andersoersted/inkydocker/blob/main/docs/PI_SETUP.md">
      Step-by-step guide <ExternalLink className="h-3 w-3" />
    </a>
  </div>
}
