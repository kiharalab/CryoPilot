// The Workflow tab: one reconstruction session as a graph of its CryoSPARC
// jobs, RELION jobs, and the agent's code steps. Read only; the agent never
// sees it. Pass `data` to show a payload without a server (the dev page does).
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Info, LocateFixed, Maximize, Minus, Plus, RefreshCw, Search, Workflow, X } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { hasActiveJobs, isActiveState, sessionState, toDate } from '../../lib/format'
import { useApp, useCurrentSession } from '../../store/app'
import { Button, EmptyState, IconButton, InlineError, Popover, PopoverContent, PopoverTrigger, Skeleton, Spinner, StatusDot } from '../../components/ui'
import { Lightbox } from '../chat/ImageGrid'
import { filterGraph, layoutGraph, lineage, rankMatches } from './layout'
import { GraphCanvas } from './GraphCanvas'
import { Legend } from './Legend'
import { NodeDetails } from './NodeDetails'
import { SYSTEM_LABELS } from './stages'

const POLL_MS = 10000
const SYSTEMS = ['cryosparc', 'relion', 'code']
const ALL_SYSTEMS = { cryosparc: true, relion: true, code: true }

// Last answer per session, so switching sessions shows the graph at once.
const graphCache = new Map()

function sessionTime(session) {
  return toDate(session.updated_at || session.created_at)?.getTime() ?? 0
}

export function WorkflowPanel({ active, data }) {
  if (data !== undefined) return <WorkflowView data={data} shown={active} />
  return <LiveWorkflow active={active} />
}

/** Follows the conversation like the Maps tab: the open reconstruction session, else the newest one. */
function LiveWorkflow({ active }) {
  const project = useApp((state) => state.project)
  const workbenchOpen = useApp((state) => state.workbenchOpen)
  const current = useCurrentSession()

  const sessions = useMemo(
    () => (project?.sessions || []).filter((session) => session.kind === 'reconstruction').sort((a, b) => sessionTime(b) - sessionTime(a)),
    [project?.sessions],
  )

  if (!project) {
    return (
      <EmptyState icon={Workflow} title="No project open">
        Choose or create a project in the sidebar to see its workflow.
      </EmptyState>
    )
  }
  if (!sessions.length) {
    return (
      <EmptyState icon={Workflow} title="No reconstructions in this project">
        The workflow graph shows a reconstruction session: its CryoSPARC jobs, RELION jobs, and the agent's code steps.
      </EmptyState>
    )
  }
  const session = (current?.kind === 'reconstruction' && sessions.find((entry) => entry.id === current.id)) || sessions[0]
  return <SessionWorkflow key={session.id} session={session} shown={active && workbenchOpen} />
}

function SessionWorkflow({ session, shown }) {
  const running = isActiveState(sessionState(session))
  const [data, setData] = useState(() => graphCache.get(session.id)?.data || null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const inFlightRef = useRef(false)
  const againRef = useRef(false)
  const wasRunningRef = useRef(running)

  const load = useCallback(
    async ({ quiet = false, final = false } = {}) => {
      // A slow answer must not pile up requests behind it. The load after a stop must not be lost, so it waits its turn.
      if (inFlightRef.current) {
        if (final) againRef.current = true
        return
      }
      inFlightRef.current = true
      if (!quiet) setLoading(true)
      try {
        const result = await api.workflow(session.id)
        graphCache.set(session.id, { data: result, at: Date.now() })
        setData(result)
        setError(null)
      } catch (err) {
        setError(err.message)
      } finally {
        inFlightRef.current = false
        setLoading(false)
        if (againRef.current) {
          againRef.current = false
          load({ quiet: true })
        }
      }
    },
    [session.id],
  )

  // When the session stops, load once more so the final state shows; if the tab is hidden, the next showing loads it.
  useEffect(() => {
    const stopped = wasRunningRef.current && !running
    wasRunningRef.current = running
    if (!stopped) return
    if (shown) load({ quiet: true, final: true })
    else graphCache.delete(session.id)
  }, [running, shown, session.id, load])

  const polling = running || hasActiveJobs(data?.nodes)
  // Load when first shown; poll while the agent runs, the tab is in front, and the page is visible.
  useEffect(() => {
    if (!shown) return undefined
    const cached = graphCache.get(session.id)
    if (!cached || Date.now() - cached.at > POLL_MS) load({ quiet: Boolean(cached) })
    if (!polling) return undefined
    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') load({ quiet: true })
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [shown, polling, session.id, load])

  return (
    <WorkflowView
      data={data}
      error={error}
      loading={loading}
      onRefresh={() => load()}
      sessionId={session.id}
      title={session.title}
      running={running}
      shown={shown}
    />
  )
}

/** Keeps the previous node object when a poll returns the same node, so its card does not render again. */
function useStableNodes(nodes) {
  const cacheRef = useRef(new Map())
  return useMemo(() => {
    const next = new Map()
    const result = (nodes || []).map((node) => {
      const signature = JSON.stringify(node)
      const previous = cacheRef.current.get(node.id)
      const kept = previous && previous.signature === signature ? previous : { signature, node }
      next.set(node.id, kept)
      return kept.node
    })
    cacheRef.current = next
    return result
  }, [nodes])
}

function WorkflowView({ data, error = null, loading = false, onRefresh, sessionId = null, title, running = false, shown }) {
  const warnings = Object.entries(data?.sources || {}).filter(([, source]) => source?.warning)
  let body = null
  if (!data && !error) body = <LoadingGraph />
  else if (!data && error) {
    body = (
      <div className="p-3">
        <InlineError>{error}</InlineError>
        <Button size="sm" variant="ghost" icon={RefreshCw} className="mt-2" onClick={onRefresh}>
          Try again
        </Button>
      </div>
    )
  } else if (!data.project_uid) {
    body = (
      <EmptyState icon={Workflow} title="No CryoSPARC project yet">
        {data.reason || 'The reconstruction agent creates its CryoSPARC project when it starts. Jobs appear here as they run.'}
      </EmptyState>
    )
  } else if (!data.nodes?.length) {
    body = (
      <EmptyState icon={Workflow} title="No jobs yet">
        Jobs and code steps appear here as the reconstruction agent runs them.
      </EmptyState>
    )
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      {title || onRefresh ? (
        <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3">
          {running ? <StatusDot state="running" /> : null}
          <span className="min-w-0 truncate text-sm font-medium text-fg">{title}</span>
          {data?.project_uid ? (
            <span className="shrink-0 font-mono text-xs text-faint">
              {data.project_uid}
              {data.workspace_uid ? ` ${data.workspace_uid}` : ''}
            </span>
          ) : null}
          <span className="ml-auto" />
          {onRefresh ? (
            loading ? (
              <span className="flex h-7 w-7 items-center justify-center">
                <Spinner />
              </span>
            ) : (
              <IconButton icon={RefreshCw} label="Refresh" size="sm" onClick={onRefresh} />
            )
          ) : null}
        </div>
      ) : null}
      {data && error ? <p className="mx-3 mt-2 shrink-0 text-xs text-danger">Could not refresh: {error}</p> : null}
      {warnings.length ? (
        <div className="flex shrink-0 flex-col gap-1 border-b border-line px-2 py-1.5">
          {warnings.map(([key, source]) => (
            <p key={key} className="flex items-start gap-2 rounded-md bg-subtle px-2.5 py-1.5 text-xs text-muted">
              <Info size={13} strokeWidth={1.75} className="mt-px shrink-0" />
              <span className="min-w-0">{source.warning}</span>
            </p>
          ))}
        </div>
      ) : null}
      {body || <GraphView key={sessionId || 'fixture'} data={data} sessionId={sessionId} shown={shown} />}
    </div>
  )
}

function GraphView({ data, sessionId, shown }) {
  const openJob = useApp((state) => state.openJob)
  const nodes = useStableNodes(data.nodes)
  const edges = data.edges || []
  const [systems, setSystems] = useState(ALL_SYSTEMS)
  const [hideFailed, setHideFailed] = useState(false)
  const [query, setQuery] = useState('')
  const [matchIndex, setMatchIndex] = useState(-1)
  const [selectedId, setSelectedId] = useState(null)
  const [hoveredId, setHoveredId] = useState(null)
  const [legendOpen, setLegendOpen] = useState(false)
  const [gallery, setGallery] = useState([])
  const [galleryIndex, setGalleryIndex] = useState(-1)
  const [zoom, setZoom] = useState(1)
  const canvasRef = useRef(null)

  const nodesById = useMemo(() => new Map(nodes.map((node) => [node.id, node])), [nodes])
  const counts = useMemo(() => {
    const result = { cryosparc: 0, relion: 0, code: 0 }
    for (const node of nodes) if (!node.outside && node.system in result) result[node.system] += 1
    return result
  }, [nodes])
  const hiddenStatusCount = useMemo(() => nodes.filter((node) => !node.outside && (node.status === 'failed' || node.status === 'killed')).length, [nodes])

  const filtered = useMemo(() => filterGraph(nodes, edges, { systems, hideFailed }), [nodes, edges, systems, hideFailed])
  const edgesById = useMemo(() => new Map(filtered.edges.map((edge) => [edge.id, edge])), [filtered])

  // A poll that only changes statuses keeps the same picture, so the layout depends on the ids alone.
  const structure = useMemo(
    () => `${filtered.nodes.map((node) => node.id).join('\n')}\n--\n${filtered.edges.map((edge) => `${edge.id}|${edge.source}|${edge.target}|${edge.kind}`).join('\n')}`,
    [filtered],
  )
  const filteredRef = useRef(filtered)
  filteredRef.current = filtered
  const layout = useMemo(() => {
    const result = layoutGraph(filteredRef.current.nodes, filteredRef.current.edges)
    return { ...result, byId: new Map(result.nodes.map((box) => [box.id, box])) }
  }, [structure])

  const matches = useMemo(
    () => rankMatches(filterGraph(filtered.nodes, [], { query }).matches, query, nodesById, layout.byId),
    [filtered, query, layout, nodesById],
  )
  const matchSet = useMemo(() => new Set(matches), [matches])
  const currentMatch = matchIndex >= 0 ? matches[matchIndex % matches.length] : null

  const focusId = hoveredId && nodesById.has(hoveredId) ? hoveredId : selectedId && layout.byId.has(selectedId) ? selectedId : null
  const focusSet = useMemo(() => {
    if (!focusId) return null
    const { up, down } = lineage(focusId, filtered.edges)
    return new Set([focusId, ...up, ...down])
  }, [focusId, filtered])

  const selected = selectedId ? nodesById.get(selectedId) : null

  // The newest running node, else the newest node by creation time.
  const newestId = useMemo(() => {
    const time = (node) => toDate(node.created_at)?.getTime() ?? -Infinity
    const shown = filtered.nodes.filter((node) => !node.outside)
    const running = shown.filter((node) => node.status === 'running')
    let best = null
    for (const node of running.length ? running : shown) if (!best || time(node) >= time(best)) best = node
    return best?.id ?? null
  }, [filtered])

  const onSelect = useCallback((id) => setSelectedId((current) => (current === id ? null : id)), [])
  const selectFromList = useCallback(
    (id) => {
      setSelectedId(id)
      canvasRef.current?.centerOn(id)
    },
    [],
  )
  const onHover = useCallback((id) => setHoveredId(id), [])
  const onBackgroundClick = useCallback(() => setSelectedId(null), [])

  // Escape closes the details, but not while the picture viewer or the legend has it.
  useEffect(() => {
    if (!shown || !selected || galleryIndex >= 0 || legendOpen) return undefined
    const onKeyDown = (event) => {
      if (event.key === 'Escape' && !event.defaultPrevented) setSelectedId(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [shown, selected, galleryIndex, legendOpen])

  const nextMatch = (step) => {
    if (!matches.length) return
    const index = matchIndex < 0 ? (step > 0 ? 0 : matches.length - 1) : (matchIndex + step + matches.length) % matches.length
    setMatchIndex(index)
    canvasRef.current?.centerOn(matches[index])
  }

  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1.5 border-b border-line px-2 py-1.5">
        <label className="flex h-7 min-w-[220px] flex-1 items-center gap-2 rounded-md px-2 text-sm hover:bg-subtle focus-within:bg-subtle focus-within:ring-1 focus-within:ring-line-strong">
          <Search size={14} strokeWidth={1.75} className="shrink-0 text-faint" />
          <input
            value={query}
            onChange={(event) => {
              setQuery(event.target.value)
              setMatchIndex(-1)
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                nextMatch(event.shiftKey ? -1 : 1)
              } else if (event.key === 'Escape' && query) {
                event.preventDefault()
                setQuery('')
                setMatchIndex(-1)
              }
            }}
            placeholder="Search jobs and code steps"
            aria-label="Search by identifier, type, or title"
            className="min-w-0 flex-1 bg-transparent text-fg outline-none placeholder:text-faint"
          />
          {query ? (
            <>
              <span className="shrink-0 text-xs tabular-nums text-faint" aria-live="polite">
                {matches.length ? `${matchIndex >= 0 ? (matchIndex % matches.length) + 1 : 0} of ${matches.length}` : 'No match'}
              </span>
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => {
                  setQuery('')
                  setMatchIndex(-1)
                }}
                className="text-faint hover:text-fg"
              >
                <X size={13} />
              </button>
            </>
          ) : null}
        </label>
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Show systems">
          {SYSTEMS.map((system) => (
            <Toggle
              key={system}
              pressed={systems[system]}
              onClick={() => setSystems((current) => ({ ...current, [system]: !current[system] }))}
              title={`${systems[system] ? 'Hide' : 'Show'} ${system === 'code' ? 'code steps' : `${SYSTEM_LABELS[system]} jobs`}`}
            >
              {SYSTEM_LABELS[system]}
              <span className="tabular-nums text-faint">{counts[system]}</span>
            </Toggle>
          ))}
          {hiddenStatusCount ? (
            <Toggle pressed={hideFailed} onClick={() => setHideFailed((value) => !value)} title="Hide failed and killed jobs">
              Hide failed and killed
              <span className="tabular-nums text-faint">{hiddenStatusCount}</span>
            </Toggle>
          ) : null}
        </div>
        <Popover open={legendOpen} onOpenChange={setLegendOpen}>
          <PopoverTrigger asChild>
            <IconButton icon={Info} label="Legend" size="sm" active={legendOpen} />
          </PopoverTrigger>
          <PopoverContent align="end">
            <Legend />
          </PopoverContent>
        </Popover>
      </div>

      <div className="relative min-h-0 flex-1 overflow-hidden">
        {filtered.nodes.length ? (
          <GraphCanvas
            ref={canvasRef}
            layout={layout}
            fitKey={`${SYSTEMS.map((system) => systems[system]).join()}|${hideFailed}`}
            nodesById={nodesById}
            edgesById={edgesById}
            focusSet={focusSet}
            selectedId={selectedId}
            matchSet={matchSet}
            currentMatch={currentMatch}
            onSelect={onSelect}
            onHover={onHover}
            onBackgroundClick={onBackgroundClick}
            onZoomChange={setZoom}
            detailsOpen={Boolean(selected)}
          />
        ) : (
          <EmptyState icon={Workflow} title="Nothing to show">
            The switches above hide every job.
          </EmptyState>
        )}

        {filtered.nodes.length ? (
          <div className="absolute bottom-2 left-2 flex items-center gap-0.5 rounded-lg border border-line bg-elevated p-0.5 shadow-popover">
            <IconButton icon={Minus} label="Zoom out" size="sm" onClick={() => canvasRef.current?.zoomBy(1 / 1.25)} />
            <span className="w-10 text-center text-xs tabular-nums text-muted" aria-label="Zoom level">
              {Math.round(zoom * 100)}%
            </span>
            <IconButton icon={Plus} label="Zoom in" size="sm" onClick={() => canvasRef.current?.zoomBy(1.25)} />
            <IconButton icon={Maximize} label="Fit the graph" size="sm" onClick={() => canvasRef.current?.fit()} />
            {newestId ? <IconButton icon={LocateFixed} label="Go to the newest job" size="sm" onClick={() => canvasRef.current?.centerOn(newestId)} /> : null}
          </div>
        ) : null}

        {selected ? (
          <div className="absolute inset-y-0 right-0 z-10 w-[min(360px,88%)] border-l border-line bg-canvas shadow-popover">
            <NodeDetails
              node={selected}
              sessionId={sessionId}
              nodesById={nodesById}
              edges={edges}
              cryosparcUrl={data.cryosparc_url}
              onSelect={selectFromList}
              onClose={() => setSelectedId(null)}
              onOpenImages={(images, index) => {
                setGallery(images)
                setGalleryIndex(index)
              }}
              onShowMaps={() => openJob(sessionId, selected.label)}
            />
          </div>
        ) : null}
      </div>

      <Lightbox images={gallery} index={galleryIndex} onIndexChange={setGalleryIndex} />
    </>
  )
}

function Toggle({ pressed, onClick, title, children }) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      title={title}
      onClick={onClick}
      className={cx(
        'inline-flex h-6 items-center gap-1.5 rounded-md px-2 text-xs font-medium transition-colors',
        pressed ? 'bg-subtle text-fg ring-1 ring-line' : 'text-muted hover:bg-hover hover:text-fg',
      )}
    >
      {children}
    </button>
  )
}

function LoadingGraph() {
  return (
    <div className="flex flex-1 flex-col items-center gap-6 pt-10">
      {[0, 1, 2, 3].map((index) => (
        <Skeleton key={index} className={cx('h-12 rounded-lg', index === 2 ? 'w-72' : 'w-44')} />
      ))}
    </div>
  )
}
