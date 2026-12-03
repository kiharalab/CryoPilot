// What the lines, cards, marks, and colours of the workflow graph mean.
import { Code2 } from 'lucide-react'
import { RelionTag, StatusMark } from './NodeCard'
import { STAGES, stageColor } from './stages'

function Line({ dash, arrow }) {
  return (
    <svg width="40" height="10" viewBox="0 0 40 10" aria-hidden className="shrink-0">
      <line x1="2" y1="5" x2={arrow ? 31 : 38} y2="5" strokeLinecap="round" strokeWidth={dash === 'dot' ? 1.8 : 1.5} strokeDasharray={dash === 'dash' ? '5 4' : dash === 'dot' ? '0.5 4.5' : undefined} style={{ stroke: 'var(--muted)' }} />
      {arrow ? <path d="M30,1.5 L38,5 L30,8.5 z" style={{ fill: 'var(--muted)' }} /> : null}
    </svg>
  )
}

function Row({ sample, children }) {
  return (
    <li className="flex items-start gap-2.5">
      <span className="flex h-4 w-10 shrink-0 items-center justify-center">{sample}</span>
      <span className="min-w-0 text-xs text-muted">{children}</span>
    </li>
  )
}

export function Legend() {
  return (
    <div className="flex max-h-[min(70vh,560px)] w-[300px] flex-col gap-3 overflow-y-auto p-3">
      <section>
        <h3 className="mb-1.5 text-xs font-medium text-fg">Links</h3>
        <ul className="flex flex-col gap-1.5">
          <Row sample={<Line arrow />}>Data. A job used the output of the job above it. The arrow points to the job that used it.</Row>
          <Row sample={<Line dash="dash" />}>Reference. A code step names this job, or made it.</Row>
          <Row sample={<Line dash="dot" />}>After. The code step ran after this job. This is a position in time, not an input.</Row>
        </ul>
        <p className="mt-1.5 text-xs text-faint">A lighter link passes through jobs that are hidden by the switches.</p>
      </section>
      <section>
        <h3 className="mb-1.5 text-xs font-medium text-fg">Cards</h3>
        <ul className="flex flex-col gap-1.5">
          <Row sample={<span className="h-3.5 w-8 rounded border border-line-strong bg-elevated" />}>CryoSPARC job</Row>
          <Row sample={<span className="h-3.5 w-8 rounded border bg-elevated" style={{ borderColor: 'var(--relion)' }} />}>
            <span className="inline-flex items-center gap-1.5">
              RELION job <RelionTag />
            </span>
          </Row>
          <Row sample={<span className="flex h-3.5 w-8 items-center justify-center rounded border border-dashed border-line-strong bg-inset"><Code2 size={9} strokeWidth={2} className="text-muted" /></span>}>
            The agent's own code. ×2 means two steps in a row.
          </Row>
          <Row sample={<span className="h-3.5 w-8 rounded border border-dashed border-line-strong" />}>A parent job outside this workspace</Row>
        </ul>
      </section>
      <section>
        <h3 className="mb-1.5 text-xs font-medium text-fg">Status</h3>
        <ul className="grid grid-cols-2 gap-x-3 gap-y-1">
          {['running', 'queued', 'completed', 'failed', 'killed', 'building'].map((status) => (
            <li key={status} className="flex items-center gap-2 text-xs text-muted">
              <StatusMark status={status} />
              {status.charAt(0).toUpperCase() + status.slice(1)}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3 className="mb-1.5 text-xs font-medium text-fg">Stages</h3>
        <ul className="grid grid-cols-2 gap-x-3 gap-y-1">
          {STAGES.map((stage) => (
            <li key={stage.key} className="flex items-center gap-2 text-xs text-muted">
              <span aria-hidden className="h-3 w-[3px] shrink-0 rounded-full" style={{ background: stageColor(stage.key) }} />
              {stage.label}
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
