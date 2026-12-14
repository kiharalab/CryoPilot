// The MSA tab: an alignment (A3M, Stockholm, Clustal or aligned FASTA) drawn
// on one canvas, so alignments of thousands of sequences stay quick. A
// transparent scroller over the canvas gives native scrolling; names and the
// ruler stay in place. The first row (the query) is matched to the model in the
// viewer, so a click on any column focuses that residue there.
import { useEffect, useMemo, useRef, useState } from 'react'
import { Box, Link2, Rows3, RefreshCw } from 'lucide-react'
import { useApp } from '../../store/app'
import { basename } from '../../lib/format'
import { Button, EmptyState, IconButton, Segmented } from '../../components/ui'
import { setMsaCursor, useWorkbench } from '../workbench/store'
import { columnToPosition, conservation, linkSequence, residueColor } from './align'
import { focusResidueInViewer, sameResidue, useFocusedResidue, useLinkedModel } from './linked'
import { LoadError, LoadingSkeleton, useSequenceFile } from './SequencePanel'

const NAME_WIDTH = 168
const HEADER_HEIGHT = 34
const CELL_WIDTH = 11
const ROW_HEIGHT = 15

const integer = new Intl.NumberFormat()

export function MsaPanel({ active }) {
  const projectId = useApp((state) => state.projectId)
  const file = useWorkbench((state) => state.msa)
  const { data, error, loading, reload } = useSequenceFile(projectId, file, 'alignment', active)

  if (!file) {
    return (
      <EmptyState icon={Rows3} title="No alignment open">
        Open an A3M, Stockholm or Clustal file from the Files tab or a link in the conversation. The modeling agent can show one here too.
      </EmptyState>
    )
  }
  if (error) return <LoadError error={error} onRetry={reload} />
  if (!data) return <LoadingSkeleton />
  return <AlignmentView file={file} data={data} active={active} loading={loading} onReload={reload} />
}

function AlignmentView({ file, data, active, loading, onReload }) {
  const model = useLinkedModel()
  const focused = useFocusedResidue(model)
  const [mode, setMode] = useState('type')
  const [hover, setHover] = useState(null)
  const scrollerRef = useRef(null)
  const canvasRef = useRef(null)
  const rows = data.rows || []
  const columns = data.columns || 0
  const query = rows[0]?.sequence || ''

  const conserved = useMemo(() => conservation(rows, columns), [rows, columns])
  const link = useMemo(() => (model ? linkSequence(data.query?.sequence || '', model.chains) : null), [model, data.query?.sequence])
  // Query position -> alignment column, for marking the residue focused in the viewer.
  const focusedColumn = useMemo(() => {
    if (!focused || !link || String(focused.chain) !== String(link.chain)) return -1
    let position = -1
    for (const [index, residue] of link.map) {
      if (sameResidue({ ...residue, chain: link.chain }, focused)) {
        position = index
        break
      }
    }
    if (position < 0) return -1
    let seen = -1
    for (let column = 0; column < query.length; column += 1) {
      if (query[column] !== '-') seen += 1
      if (seen === position) return column
    }
    return -1
  }, [focused, link, query])

  const cursor = file.cursor
  const view = useRef({})
  view.current = { rows, columns, conserved, mode, cursor, focusedColumn, query }

  // ------------------------------------------------------------ drawing
  const frame = useRef(0)
  const draw = () => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(() => paint(canvasRef.current, scrollerRef.current, view.current))
  }

  useEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return undefined
    const observer = new ResizeObserver(draw)
    observer.observe(scroller)
    return () => {
      observer.disconnect()
      cancelAnimationFrame(frame.current)
    }
  }, [])

  useEffect(draw, [rows, columns, conserved, mode, cursor, focusedColumn, active])

  // The column focused in the viewer scrolls into view.
  useEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller || focusedColumn < 0) return
    const left = focusedColumn * CELL_WIDTH
    const visible = scroller.clientWidth - NAME_WIDTH
    if (left < scroller.scrollLeft || left + CELL_WIDTH > scroller.scrollLeft + visible) {
      scroller.scrollLeft = Math.max(0, left - visible / 2)
    }
  }, [focusedColumn])

  // ------------------------------------------------------------ pointer
  const pointAt = (event) => {
    const scroller = scrollerRef.current
    const box = scroller.getBoundingClientRect()
    const x = event.clientX - box.left
    const y = event.clientY - box.top
    if (x < NAME_WIDTH || y < HEADER_HEIGHT || x > scroller.clientWidth || y > scroller.clientHeight) return null
    const column = Math.floor((x - NAME_WIDTH + scroller.scrollLeft) / CELL_WIDTH)
    const row = Math.floor((y - HEADER_HEIGHT + scroller.scrollTop) / ROW_HEIGHT)
    if (column < 0 || column >= columns || row < 0 || row >= rows.length) return null
    return { row, column }
  }

  const residueAt = (point) => {
    if (!point || !link) return null
    const position = columnToPosition(query, point.column)
    const residue = position === null ? null : link.map.get(position)
    return residue ? { ...residue, chain: link.chain } : null
  }

  const onClick = (event) => {
    const point = pointAt(event)
    if (!point) return
    setMsaCursor(point)
    focusResidueInViewer(model, residueAt(point))
  }

  const status = hover || cursor
  const statusRow = status ? rows[status.row] : null
  const statusResidue = residueAt(status)

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3">
        <Rows3 size={15} strokeWidth={1.75} className="shrink-0 text-muted" />
        <span className="min-w-0 truncate text-sm font-medium text-fg" title={file.path}>
          {basename(file.path)}
        </span>
        <span className="shrink-0 text-xs text-muted">
          {integer.format(rows.length)} sequences{data.truncated ? ' (first 4,000)' : ''} · {integer.format(columns)} columns
        </span>
        <div className="ml-auto flex items-center gap-1">
          <Segmented
            size="sm"
            ariaLabel="Colour residues by"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'type', label: 'Type' },
              { value: 'identity', label: 'Same as query' },
            ]}
          />
          <IconButton icon={RefreshCw} label="Reload the file" size="sm" disabled={loading} onClick={onReload} />
        </div>
      </div>

      {model ? (
        <div className="flex h-7 shrink-0 items-center gap-1.5 border-b border-line px-3 text-xs text-muted">
          <Link2 size={12} strokeWidth={1.75} />
          {link
            ? `Query matched to chain ${link.chain} of ${model.label} (${Math.round(link.coverage * 100)}% modelled). Click a column to focus it.`
            : `The query does not match a chain of ${model.label}.`}
        </div>
      ) : null}

      <div className="relative min-h-0 flex-1">
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0" aria-hidden />
        <div
          ref={scrollerRef}
          className="absolute inset-0 cursor-pointer overflow-auto"
          onScroll={draw}
          onClick={onClick}
          onMouseMove={(event) => setHover(pointAt(event))}
          onMouseLeave={() => setHover(null)}
          role="grid"
          aria-label={`Alignment of ${rows.length} sequences`}
          aria-rowcount={rows.length}
          aria-colcount={columns}
        >
          <div style={{ width: NAME_WIDTH + columns * CELL_WIDTH, height: HEADER_HEIGHT + rows.length * ROW_HEIGHT }} />
        </div>
      </div>

      <div className="flex h-9 shrink-0 items-center gap-3 border-t border-line px-3 text-xs text-muted">
        {statusRow ? (
          <>
            <span className="min-w-0 truncate text-fg" title={statusRow.name}>
              {statusRow.name}
            </span>
            <span className="shrink-0 tabular-nums">
              Column {status.column + 1} <span className="text-fg">{statusRow.sequence[status.column]}</span>
            </span>
            <span className="shrink-0 tabular-nums">{Math.round((statusRow.identity || 0) * 100)}% identical to query</span>
            <span className="shrink-0 tabular-nums">{Math.round(conserved[status.column] * 100)}% conserved</span>
            {statusResidue ? (
              <span className="shrink-0 tabular-nums">
                Chain {statusResidue.chain} {statusResidue.resnum}
                {statusResidue.icode || ''}
              </span>
            ) : null}
            {statusResidue && !hover ? (
              <Button size="sm" variant="ghost" icon={Box} className="ml-auto" onClick={() => focusResidueInViewer(model, statusResidue, true)}>
                View in 3D
              </Button>
            ) : null}
          </>
        ) : (
          <span>
            Query {data.query?.name ? `${data.query.name}, ` : ''}
            {integer.format(data.query?.length || 0)} residues.
          </span>
        )}
      </div>
    </div>
  )
}

// -------------------------------------------------------------- painting
function tokens() {
  const style = getComputedStyle(document.documentElement)
  const token = (name) => style.getPropertyValue(name).trim()
  return {
    canvas: token('--canvas') || '#fff',
    fg: token('--fg') || '#111',
    muted: token('--muted') || '#666',
    faint: token('--faint') || '#999',
    line: token('--line') || '#ddd',
    accent: token('--accent') || '#c28e0e',
    mono: token('--font-mono') || 'monospace',
    sans: token('--font-sans') || 'sans-serif',
  }
}

function paint(canvas, scroller, { rows, columns, conserved, mode, cursor, focusedColumn, query }) {
  if (!canvas || !scroller) return
  const width = scroller.clientWidth
  const height = scroller.clientHeight
  if (!width || !height) return
  const ratio = window.devicePixelRatio || 1
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
    canvas.style.width = `${width}px`
    canvas.style.height = `${height}px`
  }
  const ctx = canvas.getContext('2d')
  const theme = tokens()
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, width, height)

  const left = scroller.scrollLeft
  const top = scroller.scrollTop
  const firstColumn = Math.max(0, Math.floor(left / CELL_WIDTH))
  const lastColumn = Math.min(columns, Math.ceil((left + width - NAME_WIDTH) / CELL_WIDTH))
  const firstRow = Math.max(0, Math.floor(top / ROW_HEIGHT))
  const lastRow = Math.min(rows.length, Math.ceil((top + height - HEADER_HEIGHT) / ROW_HEIGHT))
  const x = (column) => NAME_WIDTH + column * CELL_WIDTH - left
  const y = (row) => HEADER_HEIGHT + row * ROW_HEIGHT - top

  // Cells
  ctx.save()
  ctx.beginPath()
  ctx.rect(NAME_WIDTH, HEADER_HEIGHT, width - NAME_WIDTH, height - HEADER_HEIGHT)
  ctx.clip()
  ctx.font = `11px ${theme.mono}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  for (let row = firstRow; row < lastRow; row += 1) {
    const text = rows[row].sequence
    const rowY = y(row)
    for (let column = firstColumn; column < lastColumn; column += 1) {
      const letter = text[column]
      if (!letter || letter === '-') continue
      const fill = mode === 'identity' ? (letter === query[column] ? theme.accent : null) : residueColor(letter)
      if (fill) {
        ctx.globalAlpha = mode === 'identity' ? 0.28 : 0.3
        ctx.fillStyle = fill
        ctx.fillRect(x(column), rowY, CELL_WIDTH, ROW_HEIGHT)
        ctx.globalAlpha = 1
      }
      ctx.fillStyle = row === 0 ? theme.fg : fill || mode === 'identity' ? theme.fg : theme.muted
      ctx.fillText(letter, x(column) + CELL_WIDTH / 2, rowY + ROW_HEIGHT / 2 + 0.5)
    }
  }
  // The column focused in the viewer, and the cell picked here.
  if (focusedColumn >= 0) {
    ctx.globalAlpha = 0.16
    ctx.fillStyle = theme.accent
    ctx.fillRect(x(focusedColumn), HEADER_HEIGHT, CELL_WIDTH, height)
    ctx.globalAlpha = 1
  }
  if (cursor && cursor.column >= 0 && cursor.row >= 0) {
    ctx.strokeStyle = theme.fg
    ctx.lineWidth = 1
    ctx.strokeRect(x(cursor.column) + 0.5, y(cursor.row) + 0.5, CELL_WIDTH - 1, ROW_HEIGHT - 1)
  }
  ctx.restore()

  // Header: column numbers and conservation bars.
  ctx.fillStyle = theme.canvas
  ctx.fillRect(NAME_WIDTH, 0, width - NAME_WIDTH, HEADER_HEIGHT)
  ctx.save()
  ctx.beginPath()
  ctx.rect(NAME_WIDTH, 0, width - NAME_WIDTH, HEADER_HEIGHT)
  ctx.clip()
  ctx.font = `10px ${theme.sans}`
  ctx.textAlign = 'left'
  ctx.textBaseline = 'top'
  ctx.fillStyle = theme.faint
  for (let column = firstColumn - (firstColumn % 10); column < lastColumn; column += 10) {
    if (column < 0) continue
    ctx.fillRect(x(column), 11, 1, 3)
    ctx.fillText(String(column + 1), x(column) + 2, 2)
  }
  for (let column = firstColumn; column < lastColumn; column += 1) {
    const share = conserved[column] || 0
    const bar = Math.max(1, Math.round(share * 15))
    ctx.fillStyle = column === focusedColumn ? theme.accent : share >= 0.8 ? theme.muted : theme.faint
    ctx.fillRect(x(column) + 1, HEADER_HEIGHT - 3 - bar, CELL_WIDTH - 2, bar)
  }
  ctx.restore()
  ctx.fillStyle = theme.line
  ctx.fillRect(0, HEADER_HEIGHT - 1, width, 1)

  // Names
  ctx.fillStyle = theme.canvas
  ctx.fillRect(0, 0, NAME_WIDTH, height)
  ctx.save()
  ctx.beginPath()
  ctx.rect(0, HEADER_HEIGHT, NAME_WIDTH - 8, height - HEADER_HEIGHT)
  ctx.clip()
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  for (let row = firstRow; row < lastRow; row += 1) {
    ctx.font = `${row === 0 ? '600 ' : ''}11px ${theme.sans}`
    ctx.fillStyle = row === 0 || cursor?.row === row ? theme.fg : theme.muted
    ctx.fillText(rows[row].name.split(/\s/)[0] || `Sequence ${row + 1}`, 10, y(row) + ROW_HEIGHT / 2 + 0.5)
  }
  ctx.restore()
  ctx.font = `10px ${theme.sans}`
  ctx.textBaseline = 'top'
  ctx.fillStyle = theme.faint
  ctx.fillText('Column', 10, 2)
  ctx.fillText('Conservation', 10, 17)
  ctx.fillStyle = theme.line
  ctx.fillRect(NAME_WIDTH - 1, 0, 1, height)
}
