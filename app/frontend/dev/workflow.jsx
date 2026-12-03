// Development fixture: the Workflow tab on a payload from this folder, without a server.
// workflow-sample.json by default; ?src=<file name>.json loads another file here
// (real payloads are kept as *.local.json, which git ignores).
// Not part of the build. Open /dev/workflow.html under `npm run dev`.
import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '../src/styles.css'
import { Button, Segmented, TooltipProvider } from '../src/components/ui'
import { WorkflowPanel } from '../src/features/workflow/WorkflowPanel'

const STATUS_CYCLE = ['running', 'completed', 'failed', 'queued']

function sourceName() {
  const name = new URLSearchParams(window.location.search).get('src') || 'workflow-sample.json'
  return /^[\w.-]+\.json$/.test(name) ? name : null
}

function Fixture() {
  const [dark, setDark] = useState(() => window.matchMedia('(prefers-color-scheme: dark)').matches)
  const [width, setWidth] = useState('narrow')
  const [payload, setPayload] = useState(null)
  const [error, setError] = useState(null)
  const [polls, setPolls] = useState(0)
  const [note, setNote] = useState('')
  const name = sourceName()

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])

  useEffect(() => {
    if (!name) {
      setError('The src parameter must be a file name in app/frontend/dev, such as workflow-real.local.json.')
      return
    }
    fetch(`./${name}`)
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(`${name}: ${response.status}`))))
      .then(setPayload)
      .catch((err) => setError(err.message))
  }, [name])

  // A poll as the server sends it: a new object with one node's status changed.
  const simulatePoll = () => {
    const next = structuredClone(payload)
    const candidates = next.nodes.filter((node) => !node.outside)
    if (!candidates.length) return
    const node = candidates[(polls * 7) % candidates.length]
    const before = node.status
    node.status = STATUS_CYCLE[(STATUS_CYCLE.indexOf(node.status) + 1) % STATUS_CYCLE.length]
    setPolls((value) => value + 1)
    setPayload(next)
    setNote(`${node.label}: ${before} to ${node.status}`)
  }

  // A poll that adds a running job under an existing one, as a live run does.
  const simulateNewJob = () => {
    const next = structuredClone(payload)
    const jobs = next.nodes.filter((node) => node.system === 'cryosparc' && !node.outside)
    if (!jobs.length) return
    const parent = jobs[(polls * 13) % jobs.length]
    const numbers = jobs.map((node) => Number(String(node.label).replace(/\D/g, '')) || 0)
    const label = `J${Math.max(0, ...numbers) + 1}`
    const id = `cs:${label}`
    next.nodes.push({ ...parent, id, label, uid: label, status: 'running', created_at: new Date().toISOString(), started_at: null, completed_at: null, is_final_result: false, title: `Simulated child of ${parent.label}` })
    next.edges.push({ id: `data:${parent.id}->${id}`, source: parent.id, target: id, kind: 'data', label: null })
    setPolls((value) => value + 1)
    setPayload(next)
    setNote(`${label} added under ${parent.label}`)
  }

  return (
    <div className="flex h-full flex-col bg-sidebar text-fg">
      <div className="flex shrink-0 flex-wrap items-center gap-2 px-4 py-2">
        <span className="text-sm font-medium">Workflow graph</span>
        <span className="font-mono text-xs text-faint">{name}</span>
        <span className="ml-auto text-xs text-muted">{note}</span>
        <Segmented
          size="sm"
          ariaLabel="Panel width"
          value={width}
          onChange={setWidth}
          options={[
            { value: 'narrow', label: 'Workbench width' },
            { value: 'wide', label: 'Full width' },
          ]}
        />
        <Button size="sm" onClick={simulatePoll} disabled={!payload}>
          Simulate a poll
        </Button>
        <Button size="sm" onClick={simulateNewJob} disabled={!payload}>
          Simulate a new job
        </Button>
        <Button size="sm" onClick={() => setDark((value) => !value)}>
          {dark ? 'Light theme' : 'Dark theme'}
        </Button>
      </div>
      <div className="flex min-h-0 flex-1 justify-end px-4 pb-4">
        <div className={width === 'narrow' ? 'flex h-full w-[560px] flex-col overflow-hidden rounded-xl border border-line bg-canvas' : 'flex h-full w-full flex-col overflow-hidden rounded-xl border border-line bg-canvas'}>
          {error ? <p className="p-4 text-sm text-danger">{error}</p> : payload ? <WorkflowPanel active data={payload} /> : null}
        </div>
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')).render(
  <TooltipProvider>
    <Fixture />
  </TooltipProvider>,
)
