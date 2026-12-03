// One card of the workflow graph. Cards get only primitive flags, so a pan,
// a zoom, or a poll that changes nothing about a card does not render it again.
import { memo } from 'react'
import { Code2, Star } from 'lucide-react'
import { cx } from '../../lib/cx'
import { formatResolution } from '../../lib/format'
import { ORIGIN_TAGS, stageColor, statusLabel } from './stages'

const MARKS = {
  running: 'bg-accent animate-pulse-dot',
  completed: 'bg-success',
  failed: 'bg-danger',
  killed: 'bg-faint opacity-60',
  queued: 'border-[1.5px] border-muted',
  building: 'border-[1.5px] border-dashed border-faint',
  unknown: 'border border-line-strong',
}

export function StatusMark({ status, className }) {
  return (
    <span
      aria-hidden
      title={statusLabel(status)}
      className={cx('inline-block h-2 w-2 shrink-0 rounded-full', MARKS[status] || MARKS.unknown, className)}
    />
  )
}

export function RelionTag() {
  return (
    <span
      className="shrink-0 rounded px-1 text-[10px] font-semibold leading-4 tracking-wide"
      style={{ color: 'var(--relion)', background: 'color-mix(in srgb, var(--relion) 13%, transparent)' }}
    >
      RELION
    </span>
  )
}

function cardLabel(node) {
  const parts = [node.label]
  if (node.outside) parts.push('parent job outside this workspace')
  else {
    parts.push(node.system === 'code' ? node.title || node.type_title : node.type_title || node.type)
    parts.push(statusLabel(node.status))
    if (node.resolution_A) parts.push(formatResolution(node.resolution_A))
    if (node.is_final_result) parts.push('final result')
  }
  return parts.filter(Boolean).join(', ')
}

/** "×3" for a code node that holds several steps. */
function stepCount(node) {
  const count = node.details?.steps?.length || 0
  return count > 1 ? `×${count}` : ''
}

export const NodeCard = memo(function NodeCard({ node, x, y, width, height, dim, selected, matched, current, onSelect, onHover }) {
  const common = {
    type: 'button',
    'data-node-id': node.id,
    'aria-label': cardLabel(node),
    'aria-pressed': selected,
    onClick: () => onSelect(node.id),
    onPointerEnter: () => onHover(node.id),
    onPointerLeave: () => onHover(null),
    onFocus: () => onHover(node.id),
    onBlur: () => onHover(null),
    style: { left: x, top: y, width, height, ...(node.system === 'relion' && !node.outside ? { borderColor: 'var(--relion)' } : null) },
  }
  const frame = cx(
    'absolute overflow-hidden text-left transition-[opacity,box-shadow] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent',
    dim && 'opacity-30',
    selected && 'ring-2 ring-accent',
    matched && 'outline-2 outline-offset-2 outline-warning',
    matched && !current && 'outline-dashed',
  )

  if (node.outside) {
    return (
      <button
        {...common}
        title="Parent job outside this workspace"
        className={cx(frame, 'flex items-center justify-center rounded-md border border-dashed border-line-strong bg-transparent hover:bg-subtle')}
      >
        <span className="truncate px-2 font-mono text-xs text-faint">{node.label}</span>
      </button>
    )
  }

  const band = <span aria-hidden className="absolute inset-y-0 left-0 w-[3px]" style={{ background: stageColor(node.stage) }} />

  if (node.system === 'code') {
    return (
      <button {...common} className={cx(frame, 'flex flex-col justify-center gap-0.5 rounded-md border border-dashed border-line-strong bg-inset py-1 pl-3 pr-2 hover:bg-subtle')}>
        {band}
        <span className="flex min-w-0 items-center gap-1.5">
          <Code2 size={12} strokeWidth={2} className="shrink-0 text-muted" />
          <span className="text-xs font-medium text-fg">{node.label}</span>
          {stepCount(node) ? <span className="text-2xs tabular-nums text-muted">{stepCount(node)}</span> : null}
          <StatusMark status={node.status} className="ml-auto" />
        </span>
        {node.title ? <span className="truncate text-2xs text-muted">{node.title}</span> : null}
      </button>
    )
  }

  const tag = node.system === 'relion' ? <RelionTag /> : null
  const origin = ORIGIN_TAGS[node.origin]
  return (
    <button {...common} className={cx(frame, 'flex flex-col justify-center rounded-lg border border-line bg-elevated py-1.5 pl-3 pr-2 hover:border-line-strong')}>
      {band}
      <span className="flex min-w-0 items-center gap-1.5">
        <span className="truncate font-mono text-xs font-medium text-fg">{node.label}</span>
        {origin ? <span className="shrink-0 truncate rounded bg-subtle px-1 text-[10px] leading-4 text-muted">{origin}</span> : null}
        <span className="ml-auto flex shrink-0 items-center gap-1">
          {node.is_final_result ? <Star size={11} strokeWidth={1.75} className="fill-current text-warning" aria-hidden /> : null}
          <StatusMark status={node.status} />
        </span>
      </span>
      <span className="flex min-w-0 items-center gap-1.5">
        {tag}
        <span className="min-w-0 flex-1 truncate text-2xs text-muted">{node.type_title || node.type}</span>
        {node.resolution_A ? <span className="shrink-0 text-2xs font-medium tabular-nums text-fg">{formatResolution(node.resolution_A)}</span> : null}
      </span>
      {node.title ? <span className="truncate text-2xs text-faint">{node.title}</span> : null}
    </button>
  )
})
