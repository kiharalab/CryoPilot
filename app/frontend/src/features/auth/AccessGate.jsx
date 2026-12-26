// Shown when this browser is not signed in. Without a password, CryoPilot
// prints a link with an access token when it starts; opening that link signs
// in automatically, and pasting it (or just the token) here does the same.
// Once a shared password is set (cryopilot password), this asks for it instead.
import { useState } from 'react'
import { ChevronRight } from 'lucide-react'
import { api } from '../../lib/api'
import { Button, Field, Input } from '../../components/ui'
import { BrandMark } from '../../layout/Brand'
import { Code, SetupPage, order } from '../setup/SetupPage'

export function AccessGate({ method = 'token', onDone }) {
  const [value, setValue] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const port = window.location.port || '8790'
  const byPassword = method === 'password'

  const submit = async (event) => {
    event.preventDefault()
    const secret = byPassword ? value : value.trim()
    if (!secret) {
      setError(byPassword ? 'Enter the password.' : 'Paste the access link or the token.')
      return
    }
    setBusy(true)
    setError('')
    try {
      await api.login(byPassword ? { password: secret } : { token: secret })
      await onDone()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <SetupPage width="max-w-[400px]" centered>
      <div className="flex flex-col items-center text-center">
        <span className="enter setup-glow" style={order(0)}>
          <BrandMark size={40} />
        </span>
        <h1 className="enter mt-7 text-xl font-semibold tracking-[-0.02em]" style={order(1)}>
          Sign in to CryoPilot
        </h1>
        <p className="enter mt-1.5 text-sm text-muted text-balance" style={order(2)}>
          {byPassword ? `Enter the password for ${window.location.hostname}.` : 'Paste the access link CryoPilot printed when it started.'}
        </p>
      </div>

      <form onSubmit={submit} className="enter mt-8 flex flex-col gap-4" style={order(3)} noValidate>
        <Field label={byPassword ? 'Password' : 'Access link or token'} error={error}>
          {({ id }) =>
            byPassword ? (
              <Input
                id={id}
                type="password"
                value={value}
                onChange={(event) => {
                  setValue(event.target.value)
                  setError('')
                }}
                invalid={Boolean(error)}
                autoComplete="current-password"
                autoFocus
              />
            ) : (
              <Input
                id={id}
                value={value}
                onChange={(event) => {
                  setValue(event.target.value)
                  setError('')
                }}
                invalid={Boolean(error)}
                placeholder={`http://localhost:${port}/?token=...`}
                autoComplete="off"
                spellCheck={false}
                autoFocus
                mono
              />
            )
          }
        </Field>
        <Button type="submit" variant="primary" size="lg" loading={busy} className="w-full">
          Sign in
        </Button>
      </form>

      <div className="enter mt-6 text-sm text-muted" style={order(4)}>
        {byPassword ? (
          <p className="text-center text-xs text-faint">
            Everyone uses the same password, set with <Code>cryopilot password</Code>.
          </p>
        ) : (
          <details className="group rounded-xl border border-transparent px-3 py-2 transition-colors open:border-line open:bg-subtle/60">
            <summary className="flex cursor-pointer list-none items-center justify-center gap-1 text-xs text-faint transition-colors hover:text-fg group-open:justify-start group-open:text-muted [&::-webkit-details-marker]:hidden">
              <ChevronRight size={13} strokeWidth={2} className="transition-transform duration-200 group-open:rotate-90" />
              Can’t find the link?
            </summary>
            <div className="mt-2.5 flex animate-fade-in flex-col gap-2.5 pb-1 text-left text-xs leading-relaxed">
              <p>
                <Code>cryopilot</Code> and <Code>python app/serve.py</Code> print it when they start. Set <Code>CRYOPILOT_TOKEN</Code> to keep the same link
                across restarts.
              </p>
              <p>
                From another computer, forward the port first with <Code>{`ssh -L ${port}:localhost:${port} you@server`}</Code>, then open the link.
              </p>
            </div>
          </details>
        )}
      </div>
    </SetupPage>
  )
}
