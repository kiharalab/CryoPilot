// The Sequence tab: the records of a FASTA file, in blocks of ten. Each record
// is matched to a chain of the model in the viewer (see align.js); a click on a
// residue focuses it there, and the residue focused in the viewer is marked
// here. With DAQ scores on that model, residues are coloured by score.
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { Box, Dna, Files, Link2, Link2Off, RefreshCw } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { basename } from '../../lib/format'
import { useApp } from '../../store/app'
import { Button, EmptyState, IconButton, InlineError, Segmented, Skeleton } from '../../components/ui'
import { DAQ_MODEL_KEY } from '../daq/actions'
import { formatScore } from '../daq/profileCanvas'
import { METRICS, residueValue, useDaq, useScores } from '../daq/store'
import { setSequenceCursor, useWorkbench } from '../workbench/store'
import { linkSequence, residueColor } from './align'
import { focusResidueInViewer, sameResidue, useFocusedResidue, useLinkedModel } from './linked'

const BLOCK = 10
const RESIDUE_BUDGET = 20000

export function SequencePanel({ active }) {
  const projectId = useApp((state) => state.projectId)
  const file = useWorkbench((state) => state.sequence)
  const { data, error, loading, reload } = useSequenceFile(projectId, file, 'sequence', active)

  if (!file) {
    return (
      <EmptyState icon={Dna} title="No sequence open" action={<BrowseFiles />}>
        Open a FASTA file from your project or a link in the conversation.
      </EmptyState>
    )
  }
  if (error) return <LoadError error={error} onRetry={reload} />
  if (!data) return <LoadingSkeleton />
  return <SequenceView file={file} data={data} loading={loading} onReload={reload} />
}

export function BrowseFiles() {
  const setTab = useApp((state) => state.setWorkbenchTab)
  return <Button size="sm" icon={Files} onClick={() => setTab('files')}>Browse files</Button>
}

/** Loads a sequence or alignment file of the project; reloads when it is opened again. */
export function useSequenceFile(projectId, file, kind, active) {
  const [state, setState] = useState({ data: null, error: null, loading: false, key: null })
  const [nonce, setNonce] = useState(0)
  const key = file && projectId ? `${projectId}|${file.root}|${file.path}` : null
  const wanted = Boolean(key && active)
  useEffect(() => {
    if (!wanted) return undefined
    let cancelled = false
    setState((current) => ({ ...current, loading: true, error: null, ...(current.key === key ? {} : { data: null, key }) }))
    api
      .sequenceFile(projectId, file.root, file.path, kind)
      .then((data) => !cancelled && setState({ data, error: null, loading: false, key }))
      .catch((err) => !cancelled && setState({ data: null, error: err?.message || String(err), loading: false, key }))
    return () => {
      cancelled = true
    }
    // file.root and file.path are in the key.
  }, [wanted, key, nonce, projectId, kind])
  const fresh = state.key === key
  return {
    data: fresh ? state.data : null,
    error: fresh ? state.error : null,
    loading: state.loading,
    reload: () => setNonce((value) => value + 1),
  }
}

// ------------------------------------------------------------------- view
function SequenceView({ file, data, loading, onReload }) {
  const model = useLinkedModel()
  const focused = useFocusedResidue(model)
  const scores = useDaqScoresFor(model)
  const [mode, setMode] = useState('daq')
  const [budget, setBudget] = useState(RESIDUE_BUDGET)
  const [hover, setHover] = useState(null)
  const cursor = file.cursor
  const colour = scores && mode === 'daq' ? 'daq' : 'type'

  const records = data.records || []
  const links = useMemo(
    () =>
      records.map((record) => {
        const preferred = [...(record.chains || []), file.chains?.[record.name]].filter(Boolean)
        return model ? linkSequence(record.sequence, model.chains, preferred) : null
      }),
    [records, model, file.chains],
  )

  let shown = 0
  let used = 0
  while (shown < records.length && (shown === 0 || used + records[shown].length <= budget)) {
    used += records[shown].length
    shown += 1
  }

  const pointAt = (event) => {
    const cell = event.target.closest?.('[data-index]')
    if (!cell) return null
    return { record: Number(cell.dataset.record), index: Number(cell.dataset.index) }
  }
  const residueAt = (point) => (point ? links[point.record]?.map.get(point.index) && { ...links[point.record].map.get(point.index), chain: links[point.record].chain } : null)

  const onClick = (event) => {
    const point = pointAt(event)
    if (!point) return
    setSequenceCursor(point)
    focusResidueInViewer(model, residueAt(point))
  }

  const status = hover || (cursor && cursor.index >= 0 ? cursor : null)
  const statusRecord = status ? records[status.record] : null
  const statusResidue = residueAt(status)
  const statusScore = statusResidue && scores ? scores.value(statusResidue) : null

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3">
        <Dna size={15} strokeWidth={1.75} className="shrink-0 text-muted" />
        <span className="min-w-0 truncate text-sm font-medium text-fg" title={file.path}>
          {basename(file.path)}
        </span>
        <span className="shrink-0 text-xs text-muted">
          {records.length === 1 ? '1 sequence' : `${records.length} sequences`}
          {data.truncated ? ' (first 500)' : ''}
        </span>
        <div className="ml-auto flex items-center gap-1">
          {scores ? (
            <Segmented
              size="sm"
              ariaLabel="Colour residues by"
              value={mode}
              onChange={setMode}
              options={[
                { value: 'daq', label: 'DAQ' },
                { value: 'type', label: 'Type' },
              ]}
            />
          ) : null}
          <IconButton icon={RefreshCw} label="Reload the file" size="sm" disabled={loading} onClick={onReload} />
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3" onClick={onClick} onMouseMove={(event) => setHover(pointAt(event))} onMouseLeave={() => setHover(null)}>
        <ModelNote model={model} />
        <div className="space-y-5">
          {records.slice(0, shown).map((record, recordIndex) => (
            <RecordView
              key={`${recordIndex}:${record.name}`}
              record={record}
              recordIndex={recordIndex}
              link={links[recordIndex]}
              model={model}
              colour={colour}
              scores={scores}
              cursor={cursor?.record === recordIndex ? cursor.index : -1}
              focused={focused}
            />
          ))}
        </div>
        {shown < records.length ? (
          <Button size="sm" className="mt-4" onClick={() => setBudget((value) => value + RESIDUE_BUDGET)}>
            Show {records.length - shown} more
          </Button>
        ) : null}
      </div>

      <div className="flex h-9 shrink-0 items-center gap-3 border-t border-line px-3 text-xs text-muted">
        {statusRecord ? (
          <>
            <span className="min-w-0 truncate">
              <span className="text-fg">{statusRecord.sequence[status.index]}</span> {status.index + 1} of {statusRecord.length}
            </span>
            {statusResidue ? (
              <span className="shrink-0 tabular-nums">
                Chain {statusResidue.chain} {statusResidue.resnum}
                {statusResidue.icode || ''}
              </span>
            ) : model ? (
              <span className="shrink-0">Not in the model</span>
            ) : null}
            {statusScore !== null && statusScore !== undefined ? (
              <span className="shrink-0 tabular-nums">
                {METRICS[scores.metric]?.short || 'DAQ'} {formatScore(statusScore)}
              </span>
            ) : null}
            {statusResidue && !hover ? (
              <Button size="sm" variant="ghost" icon={Box} className="ml-auto" onClick={() => focusResidueInViewer(model, statusResidue, true)}>
                View in 3D
              </Button>
            ) : null}
          </>
        ) : (
          <span>{model ? 'Click a residue to focus it in the viewer.' : 'Hover a residue to see its position.'}</span>
        )}
      </div>
    </div>
  )
}

function ModelNote({ model }) {
  if (model) return null
  return (
    <p className="mb-3 flex items-center gap-1.5 text-xs text-muted">
      <Link2Off size={13} strokeWidth={1.75} />
      Open a model in the viewer to link these residues to it.
    </p>
  )
}

const RecordView = memo(function RecordView({ record, recordIndex, link, model, colour, scores, cursor, focused }) {
  const ref = useRef(null)
  const blocks = []
  for (let start = 0; start < record.sequence.length; start += BLOCK) blocks.push(start)

  // The residue focused in the viewer, as a position of this record.
  let focusedIndex = -1
  if (focused && link && String(focused.chain) === String(link.chain)) {
    for (const [index, residue] of link.map) {
      if (sameResidue({ ...residue, chain: link.chain }, focused)) {
        focusedIndex = index
        break
      }
    }
  }

  useEffect(() => {
    if (focusedIndex < 0) return
    ref.current?.querySelector(`[data-index="${focusedIndex}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [focusedIndex])

  return (
    <section ref={ref}>
      <header className="mb-1.5 flex min-w-0 items-baseline gap-2">
        <h3 className="min-w-0 truncate text-xs font-medium text-fg" title={record.name}>
          {record.name || `Sequence ${recordIndex + 1}`}
        </h3>
        <span className="shrink-0 text-xs tabular-nums text-muted">{record.length} aa</span>
        {link ? (
          <span className="ml-auto flex shrink-0 items-center gap-1 text-xs text-muted" title={`Matched by sequence to chain ${link.chain} of ${model?.label}`}>
            <Link2 size={12} strokeWidth={1.75} />
            Chain {link.chain} · {Math.round(link.coverage * 100)}% modelled
          </span>
        ) : model ? (
          <span className="ml-auto shrink-0 text-xs text-muted">No matching chain</span>
        ) : null}
      </header>
      <div className="flex flex-wrap gap-x-2.5 gap-y-1 font-mono text-[12px] leading-none">
        {blocks.map((start) => (
          <div key={start} className="flex flex-col">
            <span className="h-3.5 select-none text-[10px] tabular-nums text-faint">{start + 1}</span>
            <div className="flex">
              {Array.from(record.sequence.slice(start, start + BLOCK)).map((letter, offset) => {
                const index = start + offset
                const residue = link?.map.get(index)
                const value = residue && colour === 'daq' ? scores.value({ ...residue, chain: link.chain }) : null
                return (
                  <span
                    key={index}
                    data-record={recordIndex}
                    data-index={index}
                    className={cx(
                      'flex h-[18px] w-[11px] cursor-pointer items-center justify-center rounded-[3px]',
                      link && !residue && 'opacity-40',
                      index === cursor && 'ring-1 ring-inset ring-fg/60',
                      index === focusedIndex && 'font-semibold ring-2 ring-inset ring-accent',
                    )}
                    style={cellStyle(letter, colour, value, scores)}
                  >
                    {letter}
                  </span>
                )
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  )
})

function cellStyle(letter, colour, value, scores) {
  if (colour === 'daq') {
    if (value === null || value === undefined) return undefined
    const share = Math.min(1, Math.abs(value) / Math.max(1e-6, scores.extent))
    const token = value < 0 ? '--daq-neg' : '--daq-pos'
    return { backgroundColor: `color-mix(in srgb, var(${token}) ${Math.round(18 + 62 * share)}%, transparent)`, color: 'var(--fg)' }
  }
  const tint = residueColor(letter)
  return tint ? { color: tint } : undefined
}

/** DAQ scores of the model, when the linked model is the one coloured by DAQ. */
export function useDaqScoresFor(model) {
  const shown = useDaq((state) => state.shown)
  const entry = useScores(model?.key === DAQ_MODEL_KEY ? shown?.result : null)
  return useMemo(() => {
    const profile = entry?.status === 'ready' ? entry.profile : null
    if (!profile || !shown) return null
    const metric = shown.metric || 'aa_mean'
    const byResidue = new Map()
    for (const chain of profile.chains) {
      for (const residue of chain.residues) byResidue.set(`${chain.id}:${residue.resnum}${residue.icode || ''}`, residueValue(residue, metric))
    }
    return {
      metric,
      extent: profile.extent?.[metric] || 1,
      value: (residue) => byResidue.get(`${residue.chain}:${residue.resnum}${residue.icode || ''}`) ?? null,
    }
  }, [entry, shown])
}

// ----------------------------------------------------------------- states
export function LoadError({ error, onRetry }) {
  return (
    <div className="p-4">
      <InlineError>{error}</InlineError>
      <Button size="sm" icon={RefreshCw} className="mt-3" onClick={onRetry}>
        Try again
      </Button>
    </div>
  )
}

export function LoadingSkeleton() {
  return (
    <div className="space-y-3 p-4" aria-hidden>
      <Skeleton className="h-6 w-1/2" />
      <Skeleton className="h-24" />
      <Skeleton className="h-24" />
    </div>
  )
}
