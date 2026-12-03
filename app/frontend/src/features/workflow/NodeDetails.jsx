// Side panel for the selected node: its fields, times, RELION parameters, the
// code and output of each code step, the pictures the agent looked at, and
// links to the node's parents and children.
import { useLayoutEffect, useRef, useState } from 'react'
import { ChevronRight, Code2, ExternalLink, Layers, X } from 'lucide-react'
import { api } from '../../lib/api'
import { formatDateTime, formatDuration, formatResolution, pluralize, toDate } from '../../lib/format'
import { Button, IconButton } from '../../components/ui'
import { RelionTag, StatusMark } from './NodeCard'
import { ORIGIN_TAGS, SYSTEM_LABELS, stageColor, stageLabel, statusLabel } from './stages'

function duration(node) {
  const start = toDate(node.started_at)
  if (!start) return ''
  const end = toDate(node.completed_at) || (node.status === 'running' ? new Date() : null)
  return end ? formatDuration((end.getTime() - start.getTime()) / 1000) : ''
}

function Section({ title, children }) {
  return (
    <section className="border-t border-line px-4 py-3">
      <h3 className="mb-2 text-xs font-medium text-fg">{title}</h3>
      {children}
    </section>
  )
}

function Facts({ rows, mono = false }) {
  const shown = rows.filter(([, value]) => value !== null && value !== undefined && value !== '')
  if (!shown.length) return null
  return (
    <dl className="grid grid-cols-[minmax(84px,auto)_1fr] gap-x-3 gap-y-1 text-xs">
      {shown.map(([key, value]) => (
        <div key={key} className="contents">
          <dt className={mono ? 'truncate font-mono text-faint' : 'text-faint'} title={key}>
            {key}
          </dt>
          <dd className={mono ? 'min-w-0 break-all font-mono text-fg' : 'min-w-0 break-words text-fg'}>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function asText(value) {
  if (value === null || value === undefined) return ''
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

function NodeLink({ node, id, note, onSelect }) {
  if (!node) {
    return (
      <li className="flex h-7 items-center gap-2 px-2 text-xs text-faint">
        <span className="font-mono">{id}</span>
      </li>
    )
  }
  return (
    <li>
      <button
        type="button"
        onClick={() => onSelect(node.id)}
        className="flex h-7 w-full min-w-0 items-center gap-2 rounded-md px-2 text-left text-xs hover:bg-hover"
      >
        <StatusMark status={node.outside ? 'unknown' : node.status} />
        <span className="shrink-0 font-mono text-fg">{node.label}</span>
        <span className="min-w-0 flex-1 truncate text-muted">{node.outside ? 'Outside this workspace' : node.title || node.type_title}</span>
        {note ? <span className="max-w-[40%] shrink-0 truncate text-faint">{note}</span> : null}
      </button>
    </li>
  )
}

// A step without a result is running while the session runs, and unknown once it has stopped.
function stepStatus(step, nodeStatus) {
  if (step.ok === true) return 'completed'
  if (step.ok === false) return 'failed'
  return nodeStatus === 'unknown' ? 'unknown' : 'running'
}

function CodeStep({ step, number, nodeStatus }) {
  const facts = [step.tool, step.lines ? pluralize(step.lines, 'line') : '', step.created_at ? formatDateTime(step.created_at) : ''].filter(Boolean)
  return (
    <li className="rounded-lg border border-line">
      <div className="flex items-start gap-2 px-3 pt-2">
        <StatusMark status={stepStatus(step, nodeStatus)} className="mt-1" />
        <div className="min-w-0 flex-1">
          <p className="text-xs font-medium text-fg">
            Step {number}
            <span className="ml-2 font-normal text-faint">{facts.join(', ')}</span>
          </p>
          {step.summary ? <p className="mt-0.5 text-xs text-muted">{step.summary}</p> : null}
          {step.writes?.length ? (
            <ul className="mt-1 flex flex-col gap-0.5">
              {step.writes.map((path) => (
                <li key={path} className="truncate font-mono text-2xs text-muted" title={path}>
                  {path}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      </div>
      {step.note?.trim() ? <StepNote text={step.note.trim()} /> : null}
      <div className="flex flex-col gap-1 px-2 pb-2 pt-1.5">
        {step.code ? (
          <Fold title={step.code_truncated ? 'Code, first 6,000 characters' : 'Code'} text={step.code} />
        ) : null}
        {step.output ? <Fold title="Output" text={step.output} /> : null}
      </div>
    </li>
  )
}

/** What the agent wrote before the call, cut to five lines until the reader asks for all of it. */
function StepNote({ text }) {
  const ref = useRef(null)
  const [open, setOpen] = useState(false)
  const [long, setLong] = useState(false)
  useLayoutEffect(() => {
    const element = ref.current
    if (element && !open) setLong(element.scrollHeight > element.clientHeight + 1)
  }, [text, open])
  return (
    <div className="px-3 pt-1.5">
      <p ref={ref} className={open ? 'whitespace-pre-line text-xs leading-5 text-fg' : 'line-clamp-5 whitespace-pre-line text-xs leading-5 text-fg'}>
        {text}
      </p>
      {long || open ? (
        <button type="button" onClick={() => setOpen((value) => !value)} className="mt-0.5 text-xs text-muted hover:text-fg">
          {open ? 'Show less' : 'Show all'}
        </button>
      ) : null}
    </div>
  )
}

function Fold({ title, text }) {
  return (
    <details className="group">
      <summary className="flex h-6 cursor-pointer list-none items-center gap-1 rounded-md px-1 text-xs text-muted hover:bg-hover hover:text-fg [&::-webkit-details-marker]:hidden">
        <ChevronRight size={12} strokeWidth={1.75} className="transition-transform group-open:rotate-90" />
        {title}
      </summary>
      <pre className="mt-1 max-h-72 overflow-auto rounded-md bg-inset p-2 font-mono text-2xs leading-4 text-fg">{text}</pre>
    </details>
  )
}

export function NodeDetails({ node, sessionId, nodesById, edges, cryosparcUrl, onSelect, onClose, onOpenImages, onShowMaps }) {
  const parents = edges.filter((edge) => edge.target === node.id)
  const children = edges.filter((edge) => edge.source === node.id)
  const details = node.details || {}
  const steps = details.steps || []
  const images = (details.images || []).map((image, i) => ({
    src: sessionId ? api.itemImageUrl(sessionId, image.item_id, image.index) : '',
    caption: `Picture ${i + 1} of ${(details.images || []).length}`,
    description: node.title || 'Picture the agent viewed',
  }))
  const showMaps = node.system === 'cryosparc' && !node.outside && node.maps > 0
  const openCryosparc = node.system === 'cryosparc' && cryosparcUrl

  const linkNote = (edge) => {
    return edge.label || (edge.kind !== 'data' ? edge.kind : '')
  }

  return (
    <aside aria-label={`Details of ${node.label}`} className="flex h-full min-h-0 flex-col">
      <header className="flex shrink-0 items-start gap-2 px-4 pb-3 pt-3">
        <span aria-hidden className="mt-1 h-8 w-[3px] shrink-0 rounded-full" style={{ background: stageColor(node.stage) }} />
        <div className="min-w-0 flex-1">
          <p className="flex items-center gap-1.5">
            {node.system === 'code' ? <Code2 size={14} strokeWidth={1.75} className="text-muted" /> : null}
            <span className="truncate font-mono text-sm font-medium text-fg">{node.label}</span>
            {node.system === 'relion' ? <RelionTag /> : null}
          </p>
          <p className="truncate text-xs text-muted">{node.outside ? 'Parent job outside this workspace' : node.type_title || node.type}</p>
        </div>
        <IconButton icon={X} label="Close details" size="sm" onClick={onClose} />
      </header>

      <div className="min-h-0 flex-1 overflow-y-auto pb-4">
        {node.title && node.system !== 'code' ? <p className="px-4 pb-3 text-sm text-fg">{node.title}</p> : null}

        {!node.outside ? (
          <div className="px-4 pb-3">
            <Facts
              rows={[
                [
                  'Status',
                  <span key="status" className="inline-flex items-center gap-1.5">
                    <StatusMark status={node.status} />
                    {statusLabel(node.status)}
                  </span>,
                ],
                ['Resolution', node.resolution_A ? formatResolution(node.resolution_A) : ''],
                ['Final result', node.is_final_result ? 'Marked as a final result' : ''],
                ['System', SYSTEM_LABELS[node.system] || node.system],
                ['Stage', stageLabel(node.stage)],
                ['Origin', ORIGIN_TAGS[node.origin] ? `Made by ${node.origin === 'relion' ? 'a RELION job' : "the agent's code"}` : ''],
                ['Created', formatDateTime(node.created_at)],
                ['Started', formatDateTime(node.started_at)],
                ['Completed', formatDateTime(node.completed_at)],
                ['Duration', duration(node)],
                ['Maps', node.maps ? String(node.maps) : ''],
                ['Queue', details.queue_message || ''],
              ]}
            />
          </div>
        ) : null}

        {showMaps || openCryosparc ? (
          <div className="flex flex-wrap gap-2 px-4 pb-3">
            {showMaps ? (
              <Button size="sm" icon={Layers} onClick={onShowMaps}>
                Show maps
              </Button>
            ) : null}
            {openCryosparc ? (
              <Button size="sm" variant="ghost" icon={ExternalLink} onClick={() => window.open(cryosparcUrl, '_blank', 'noopener,noreferrer')}>
                Open CryoSPARC
              </Button>
            ) : null}
          </div>
        ) : null}

        {node.system === 'relion' ? (
          <>
            {details.error ? (
              <Section title="Error">
                <pre className="whitespace-pre-wrap break-words rounded-md bg-danger-soft p-2 font-mono text-2xs text-danger">{details.error}</pre>
              </Section>
            ) : null}
            {Object.keys(details.params || {}).length ? (
              <Section title="Parameters">
                <Facts mono rows={Object.entries(details.params).map(([key, value]) => [key, asText(value)])} />
              </Section>
            ) : null}
            {Object.keys(details.inputs || {}).length ? (
              <Section title="Inputs">
                <Facts mono rows={Object.entries(details.inputs).map(([key, value]) => [key, asText(value)])} />
              </Section>
            ) : null}
            {details.gpus?.length ? (
              <Section title="GPUs">
                <p className="font-mono text-xs text-fg">{details.gpus.join(', ')}</p>
              </Section>
            ) : null}
            {details.returned?.length ? (
              <Section title="Returned to CryoSPARC">
                <ul className="-mx-2 flex flex-col">
                  {details.returned.map((uid) => (
                    <NodeLink key={uid} id={uid} node={nodesById.get(`cs:${uid}`)} onSelect={onSelect} />
                  ))}
                </ul>
              </Section>
            ) : null}
          </>
        ) : null}

        {steps.length ? (
          <Section title={steps.length > 1 ? `${steps.length} code steps` : 'Code step'}>
            <ol className="flex flex-col gap-2">
              {steps.map((step, i) => (
                <CodeStep key={step.item_id ?? i} step={step} number={i + 1} nodeStatus={node.status} />
              ))}
            </ol>
          </Section>
        ) : null}

        {images.length ? (
          <Section title="Pictures the agent viewed">
            <div className="grid grid-cols-[repeat(auto-fill,minmax(80px,1fr))] gap-2">
              {images.map((image, i) => (
                <button
                  key={`${image.src}-${i}`}
                  type="button"
                  title={image.caption}
                  onClick={() => onOpenImages(images, i)}
                  className="overflow-hidden rounded-lg border border-line bg-inset transition-colors hover:border-line-strong"
                >
                  {image.src ? (
                    <img src={image.src} alt={image.caption} loading="lazy" className="aspect-square w-full object-contain" />
                  ) : (
                    <span className="flex aspect-square w-full items-center justify-center text-2xs text-faint">{image.caption}</span>
                  )}
                </button>
              ))}
            </div>
          </Section>
        ) : null}

        {parents.length ? (
          <Section title="Parents">
            <ul className="-mx-2 flex flex-col">
              {parents.map((edge) => (
                <NodeLink key={edge.id} id={edge.source} node={nodesById.get(edge.source)} note={linkNote(edge)} onSelect={onSelect} />
              ))}
            </ul>
          </Section>
        ) : null}
        {children.length ? (
          <Section title="Children">
            <ul className="-mx-2 flex flex-col">
              {children.map((edge) => (
                <NodeLink key={edge.id} id={edge.target} node={nodesById.get(edge.target)} note={linkNote(edge)} onSelect={onSelect} />
              ))}
            </ul>
          </Section>
        ) : null}
      </div>
    </aside>
  )
}
