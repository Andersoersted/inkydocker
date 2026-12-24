import { useState, type FormEvent } from 'react'
import { Eye, EyeOff, Lock, ShieldCheck } from 'lucide-react'
import { api, type AuthStatus } from '../api/client'
import { BrandLogo } from './BrandLogo'
import { Notice } from './Feedback'

interface AuthGateProps {
  status: AuthStatus
  onAuthenticated: (next: AuthStatus) => void
}

export function AuthGate({ status, onAuthenticated }: AuthGateProps) {
  const isSetup = status.setup_required
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setError('')

    const trimmedUser = username.trim()
    if (!trimmedUser) {
      setError('Enter a username.')
      return
    }
    if (trimmedUser.includes(':')) {
      setError('Username cannot contain a colon.')
      return
    }
    if (isSetup) {
      if (password.length < 8) {
        setError('Password must be at least 8 characters.')
        return
      }
      if (password !== confirmPassword) {
        setError('Passwords do not match.')
        return
      }
    } else if (!password) {
      setError('Enter your password.')
      return
    }

    setBusy(true)
    try {
      const next = isSetup
        ? await api.authSetup({ username: trimmedUser, password })
        : await api.authLogin({ username: trimmedUser, password })
      onAuthenticated(next)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-stone-50 px-4 py-10">
      <div className="w-full max-w-md rounded-2xl border border-stone-200 bg-surface p-6 shadow-sm sm:p-8">
        <div className="mb-6 flex justify-center">
          <BrandLogo />
        </div>

        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-tint text-action">
            {isSetup ? <ShieldCheck className="h-5 w-5" /> : <Lock className="h-5 w-5" />}
          </div>
          <h1 className="text-lg font-semibold text-stone-900">
            {isSetup ? 'Set up your InkyDocker login' : 'Sign in to InkyDocker'}
          </h1>
          <p className="mt-1 text-sm text-stone-500">
            {isSetup
              ? 'Choose the username and password you will use to access your displays, photos, and settings.'
              : 'Enter your username and password to manage your displays and photo library.'}
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="auth-username" className="mb-1 block text-xs font-medium text-stone-700">
              Username
            </label>
            <input
              id="auth-username"
              type="text"
              required
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder={isSetup ? 'e.g. admin' : 'Your username'}
              className="w-full rounded-xl border border-stone-300 bg-surface px-3.5 py-2.5 text-sm text-stone-900 focus:border-action focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="auth-password" className="mb-1 block text-xs font-medium text-stone-700">
              Password
            </label>
            <div className="relative">
              <input
                id="auth-password"
                type={showPassword ? 'text' : 'password'}
                required
                minLength={isSetup ? 8 : undefined}
                autoComplete={isSetup ? 'new-password' : 'current-password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={isSetup ? 'At least 8 characters' : 'Your password'}
                className="w-full rounded-xl border border-stone-300 bg-surface py-2.5 pl-3.5 pr-10 text-sm text-stone-900 focus:border-action focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                className="absolute inset-y-0 right-0 flex items-center px-3 text-stone-400 hover:text-stone-700"
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {isSetup && (
            <div>
              <label htmlFor="auth-confirm" className="mb-1 block text-xs font-medium text-stone-700">
                Confirm password
              </label>
              <input
                id="auth-confirm"
                type={showPassword ? 'text' : 'password'}
                required
                minLength={8}
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Re-enter your password"
                className="w-full rounded-xl border border-stone-300 bg-surface px-3.5 py-2.5 text-sm text-stone-900 focus:border-action focus:outline-none"
              />
            </div>
          )}

          {error && <Notice error>{error}</Notice>}

          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-xl bg-action px-4 py-2.5 text-sm font-semibold text-on-action transition hover:bg-action-hover disabled:opacity-50"
          >
            {busy
              ? isSetup
                ? 'Creating account…'
                : 'Signing in…'
              : isSetup
                ? 'Create account & sign in'
                : 'Sign in'}
          </button>
        </form>
      </div>
    </div>
  )
}
