// Development fixture: the mascot beside the CryoPilot name, the working line, the mark and the
// palette with made-up states, so they can be checked in both themes without a running agent.
// Not part of the build. Open /dev/working-line.html under `npm run dev`.
import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '../src/styles.css'
import { Button, StatusDot, Switch } from '../src/components/ui'
import { LiveLine } from '../src/features/chat/LiveLine'
import { Mascot } from '../src/features/mascot/Mascot'
import { useMascot } from '../src/features/mascot/mood'
import { BrandMark, Wordmark } from '../src/layout/Brand'

const base = { sessionId: 'fixture', kind: 'modeling', state: 'running', since: Date.now() - 754000, modelSince: Date.now() - 42000, connected: true }
const CASES = {
  Starting: { ...base, state: 'initializing', detail: 'Starting the modeling agent' },
  'Waiting for the model': base,
  Thinking: { ...base, reasoning: 'The local resolution map shows the periphery near 4.5 Å, so a tighter mask may help the next refinement.' },
  Writing: { ...base, answer: 'The refinement reached' },
  'Running a step': { ...base, stepPending: true },
  Stopping: { ...base, stopping: true },
  Disconnected: { ...base, connected: false },
}
// A run as the page sees it: the working line while it lasts, then the end of the turn, then rest.
const RUN = ['Starting', 'Waiting for the model', 'Thinking', 'Running a step', 'Writing', 'completed', 'rest', 'Thinking', 'error', 'rest']

function Fixture() {
  const [dark, setDark] = useState(() => window.matchMedia('(prefers-color-scheme: dark)').matches)
  const [step, setStep] = useState(0)
  const setFarewell = useMascot((store) => store.setFarewell)
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  useEffect(() => {
    const timer = window.setInterval(() => setStep((value) => value + 1), 4000)
    return () => window.clearInterval(timer)
  }, [])
  const now = RUN[step % RUN.length]
  const working = CASES[now]
  useEffect(() => {
    setFarewell(now === 'completed' || now === 'error' ? now : null)
  }, [now, setFarewell])
  return (
    <div className="h-full overflow-auto bg-canvas text-fg">
      <div className="mx-auto flex max-w-[792px] flex-col gap-8 px-6 py-8">
        <div className="flex items-center justify-between rounded-xl bg-sidebar px-3 py-2">
          <Wordmark className="text-[16px]" />
          <Button id="theme" onClick={() => setDark((value) => !value)}>
            {dark ? 'Light theme' : 'Dark theme'}
          </Button>
        </div>
        <section className="flex min-h-16 flex-col gap-2">
          <p className="text-sm text-faint">Now: {now}. The mascot is the mark beside the name above; the chat shows only this line.</p>
          {working ? <LiveLine {...working} /> : null}
        </section>
        <section className="flex flex-wrap items-end gap-6">
          {['logo', 'idle', 'thinking', 'happy', 'sad'].map((state) => (
            <figure key={state} className="m-0 flex flex-col items-center gap-1 text-xs text-faint">
              <Mascot state={state} size={36} />
              {state}
            </figure>
          ))}
          <Mascot state="logo" size={96} />
        </section>
        <section className="flex flex-wrap items-center gap-4">
          {[16, 20, 28, 36, 56].map((size) => (
            <BrandMark key={size} size={size} />
          ))}
        </section>
        <section className="flex flex-wrap items-center gap-4 text-sm">
          <Button variant="primary">New project</Button>
          <Button>Secondary</Button>
          <Switch checked onCheckedChange={() => {}} />
          <a className="text-accent-text underline">A link</a>
          {['running', 'queued', 'completed', 'error'].map((state) => (
            <span key={state} className="flex items-center gap-1.5 text-muted">
              <StatusDot state={state} /> {state}
            </span>
          ))}
          <span className="rounded-md bg-accent-soft px-2 py-1 text-accent-text">Selected</span>
          <span className="text-warning">Warning text</span>
        </section>
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<Fixture />)
