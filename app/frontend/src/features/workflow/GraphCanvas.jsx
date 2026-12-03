// The pannable, zoomable picture: one world translated and scaled with a CSS
// transform, edges in one SVG under the HTML cards. Panning and zooming change
// only the transform; the world itself renders again only when its props change.
import { forwardRef, memo, useCallback, useEffect, useId, useImperativeHandle, useLayoutEffect, useRef, useState } from 'react'
import { anchorShift, edgePath, edgeMidpoint } from './layout'
import { NodeCard } from './NodeCard'
import { stageColor } from './stages'

const MIN_ZOOM = 0.03
const MAX_ZOOM = 2.5
const LABEL_ZOOM = 1.4
const DRAG_THRESHOLD = 4
const FIT_PADDING = 32
const FIRST_ZOOM = 0.5
// Panning stops when only this much of the graph is still on screen.
const KEEP_IN_VIEW = 80
const MINIMAP_WIDTH = 160
const MINIMAP_HEIGHT = 120
// The details panel is min(360px, 88%) wide; the minimap moves left of it.
const DETAILS_WIDTH = 360
const DETAILS_SHARE = 0.88

const clamp = (value, low, high) => Math.min(high, Math.max(low, value))

/** Width of the canvas that the details panel leaves free. */
function visibleWidth({ width }, detailsOpen) {
  return detailsOpen ? Math.max(width - Math.min(DETAILS_WIDTH, width * DETAILS_SHARE), 0) : width
}

function fitZoom({ width, height }, graph) {
  return clamp(Math.min((width - 2 * FIT_PADDING) / Math.max(graph.width, 1), (height - 2 * FIT_PADDING) / Math.max(graph.height, 1)), MIN_ZOOM, 1)
}

export const GraphCanvas = forwardRef(function GraphCanvas(
  { layout, fitKey, nodesById, edgesById, focusSet, selectedId, matchSet, currentMatch, onSelect, onHover, onBackgroundClick, onZoomChange, detailsOpen = false },
  ref,
) {
  const containerRef = useRef(null)
  const [view, setRawView] = useState({ x: 0, y: 0, k: 1 })
  const viewRef = useRef(view)
  viewRef.current = view
  const sizeRef = useRef({ width: 0, height: 0 })
  const [sized, setSized] = useState(false)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const fittedRef = useRef(null)
  const dragRef = useRef(null)
  const draggedRef = useRef(false)
  const [panning, setPanning] = useState(false)
  const layoutRef = useRef(layout)
  layoutRef.current = layout
  const detailsOpenRef = useRef(detailsOpen)
  detailsOpenRef.current = detailsOpen

  // Every view change goes through here, so the graph can never be panned out of sight.
  const setView = useCallback((update) => {
    setRawView((current) => {
      const next = typeof update === 'function' ? update(current) : update
      const { width, height } = sizeRef.current
      const graph = layoutRef.current
      if (!width || !height || !graph) return next
      const w = graph.width * next.k
      const h = graph.height * next.k
      const keepX = Math.min(KEEP_IN_VIEW, w, width)
      const keepY = Math.min(KEEP_IN_VIEW, h, height)
      return { k: next.k, x: clamp(next.x, keepX - w, width - keepX), y: clamp(next.y, keepY - h, height - keepY) }
    })
  }, [])

  const fit = useCallback(() => {
    const { width, height } = sizeRef.current
    const current = layoutRef.current
    if (!width || !height || !current) return
    const k = fitZoom(sizeRef.current, current)
    setView({ k, x: (width - current.width * k) / 2, y: Math.max(FIT_PADDING, (height - current.height * k) / 2) })
  }, [setView])

  // A large graph opens readable: at least half size, top in view, centred on the first root.
  const firstView = useCallback(() => {
    const { width } = sizeRef.current
    const current = layoutRef.current
    if (!width || !current) return
    const k = fitZoom(sizeRef.current, current)
    if (k >= FIRST_ZOOM) {
      fit()
      return
    }
    const root = current.byId.get(current.rootId)
    const centre = root ? root.x + root.width / 2 : current.width / 2
    setView({ k: FIRST_ZOOM, x: width / 2 - centre * FIRST_ZOOM, y: FIT_PADDING })
  }, [fit, setView])

  const panTo = useCallback(
    (wx, wy) => {
      const { width, height } = sizeRef.current
      setView((current) => ({ ...current, x: width / 2 - wx * current.k, y: height / 2 - wy * current.k }))
    },
    [setView],
  )

  const zoomAt = useCallback(
    (px, py, factor) => {
      setView((current) => {
        const k = clamp(current.k * factor, MIN_ZOOM, MAX_ZOOM)
        const ratio = k / current.k
        return { k, x: px - (px - current.x) * ratio, y: py - (py - current.y) * ratio }
      })
    },
    [setView],
  )

  const zoomBy = useCallback(
    (factor) => {
      const { width, height } = sizeRef.current
      zoomAt(width / 2, height / 2, factor)
    },
    [zoomAt],
  )

  const centerOn = useCallback(
    (id) => {
      const box = layoutRef.current?.byId.get(id)
      const { width, height } = sizeRef.current
      if (!box || !width) return
      const free = visibleWidth(sizeRef.current, detailsOpenRef.current)
      setView((current) => {
        const k = Math.max(current.k, 0.8)
        return { k, x: free / 2 - (box.x + box.width / 2) * k, y: height / 2 - (box.y + box.height / 2) * k }
      })
    },
    [setView],
  )

  // Pans only when the card is covered by the details panel or off screen, and then centres it in the free part.
  const keepVisible = useCallback(
    (id) => {
      const box = layoutRef.current?.byId.get(id)
      const { width, height } = sizeRef.current
      if (!box || !width) return
      const free = visibleWidth(sizeRef.current, detailsOpenRef.current)
      setView((current) => {
        const { k } = current
        const left = current.x + box.x * k
        const top = current.y + box.y * k
        const fitsX = left >= 8 && left + box.width * k <= free - 8
        const fitsY = top >= 8 && top + box.height * k <= height - 8
        if (fitsX && fitsY) return current
        return {
          k,
          x: fitsX ? current.x : free / 2 - (box.x + box.width / 2) * k,
          y: fitsY ? current.y : height / 2 - (box.y + box.height / 2) * k,
        }
      })
    },
    [setView],
  )

  useImperativeHandle(ref, () => ({ fit, zoomBy, centerOn }), [fit, zoomBy, centerOn])

  useEffect(() => {
    if (detailsOpen && selectedId) keepVisible(selectedId)
  }, [detailsOpen, selectedId, keepVisible])

  // A refresh that changes the layout keeps one card still on screen, so the picture does not jump.
  const previousLayoutRef = useRef(null)
  useLayoutEffect(() => {
    const previous = previousLayoutRef.current
    previousLayoutRef.current = layout
    if (!previous || !layout || previous === layout || fittedRef.current !== fitKey) return
    const { width, height } = sizeRef.current
    const current = viewRef.current
    const centre = [(visibleWidth(sizeRef.current, detailsOpenRef.current) / 2 - current.x) / current.k, (height / 2 - current.y) / current.k]
    const shift = width ? anchorShift(previous, layout, centre, selectedId) : null
    if (shift && (shift.dx || shift.dy)) setView((view) => ({ ...view, x: view.x - shift.dx * view.k, y: view.y - shift.dy * view.k }))
    // Only a new layout moves the view; the selection and the key are read, not watched.
  }, [layout])

  useEffect(() => {
    onZoomChange?.(view.k)
  }, [view.k, onZoomChange])

  // Track the container size; the first time there is a size and a layout, fit the graph.
  useLayoutEffect(() => {
    const element = containerRef.current
    if (!element) return undefined
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      sizeRef.current = { width, height }
      if (width > 0 && height > 0) {
        setSized(true)
        setSize({ width, height })
      }
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  // Set the first view once there is a size and a layout, and again when the switches change the picture (a refresh does not).
  useEffect(() => {
    if (!sized || !layout || fittedRef.current === fitKey) return
    fittedRef.current = fitKey
    firstView()
  }, [sized, layout, fitKey, firstView])

  // Wheel and pinch zoom at the cursor. React's wheel listener is passive, so this one is attached by hand.
  useEffect(() => {
    const element = containerRef.current
    if (!element) return undefined
    const onWheel = (event) => {
      event.preventDefault()
      const rect = element.getBoundingClientRect()
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1)
      const factor = Math.exp(-delta * (event.ctrlKey ? 0.01 : 0.0015))
      zoomAt(event.clientX - rect.left, event.clientY - rect.top, factor)
    }
    // Safari reports a trackpad pinch as gesture events.
    let lastScale = 1
    const onGestureStart = (event) => {
      event.preventDefault()
      lastScale = 1
    }
    const onGestureChange = (event) => {
      event.preventDefault()
      const rect = element.getBoundingClientRect()
      zoomAt(event.clientX - rect.left, event.clientY - rect.top, event.scale / lastScale)
      lastScale = event.scale
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    element.addEventListener('gesturestart', onGestureStart)
    element.addEventListener('gesturechange', onGestureChange)
    return () => {
      element.removeEventListener('wheel', onWheel)
      element.removeEventListener('gesturestart', onGestureStart)
      element.removeEventListener('gesturechange', onGestureChange)
    }
  }, [zoomAt])

  const onPointerDown = (event) => {
    if (event.button !== 0) return
    draggedRef.current = false
    dragRef.current = { id: event.pointerId, startX: event.clientX, startY: event.clientY, x: viewRef.current.x, y: viewRef.current.y, moving: false }
  }
  // No click follows a drag that ended this way, so there is no click to swallow.
  const endDrag = () => {
    dragRef.current = null
    setPanning(false)
  }
  const onPointerMove = (event) => {
    const drag = dragRef.current
    if (!drag || drag.id !== event.pointerId) return
    // A release outside the window never reaches us; a move with the button up ends the drag.
    if (!(event.buttons & 1)) {
      endDrag()
      return
    }
    const dx = event.clientX - drag.startX
    const dy = event.clientY - drag.startY
    if (!drag.moving) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return
      drag.moving = true
      setPanning(true)
      try {
        containerRef.current.setPointerCapture(event.pointerId)
      } catch {
        // The pointer is gone already; the buttons check above ends the drag.
      }
    }
    setView((current) => ({ ...current, x: drag.x + dx, y: drag.y + dy }))
  }
  const onPointerUp = (event) => {
    const drag = dragRef.current
    if (!drag || drag.id !== event.pointerId) return
    // Pointer capture sends the click that ends a drag to the container; it must not select or deselect.
    if (drag.moving) {
      draggedRef.current = true
      setPanning(false)
    }
    dragRef.current = null
  }
  const onClickCapture = (event) => {
    if (!draggedRef.current) return
    draggedRef.current = false
    event.stopPropagation()
    event.preventDefault()
  }
  const onClick = (event) => {
    if (!event.target.closest('[data-node-id]')) onBackgroundClick?.()
  }
  // Focusing a card outside the view scrolls the container; turn that scroll into a pan.
  const onScroll = (event) => {
    const element = event.currentTarget
    const { scrollLeft, scrollTop } = element
    if (!scrollLeft && !scrollTop) return
    element.scrollLeft = 0
    element.scrollTop = 0
    setView((current) => ({ ...current, x: current.x - scrollLeft, y: current.y - scrollTop }))
  }

  const showAllLabels = view.k >= LABEL_ZOOM
  const minimapRight = detailsOpen ? Math.min(DETAILS_WIDTH, size.width * DETAILS_SHARE) + 8 : 8
  const showMinimap =
    Boolean(layout) &&
    size.width - minimapRight >= MINIMAP_WIDTH + 8 &&
    (layout.width * view.k > size.width || layout.height * view.k > size.height)

  return (
    <div
      ref={containerRef}
      className={panning ? 'absolute inset-0 cursor-grabbing overflow-hidden' : 'absolute inset-0 cursor-grab overflow-hidden'}
      style={{ touchAction: 'none' }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onLostPointerCapture={(event) => {
        if (dragRef.current?.id === event.pointerId) endDrag()
      }}
      onClickCapture={onClickCapture}
      onClick={onClick}
      onScroll={onScroll}
    >
      <div className="absolute left-0 top-0 origin-top-left" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}>
        {layout ? (
          <World
            layout={layout}
            nodesById={nodesById}
            edgesById={edgesById}
            focusSet={focusSet}
            selectedId={selectedId}
            matchSet={matchSet}
            currentMatch={currentMatch}
            showAllLabels={showAllLabels}
            onSelect={onSelect}
            onHover={onHover}
          />
        ) : null}
      </div>
      {showMinimap ? <Minimap layout={layout} nodesById={nodesById} view={view} size={size} right={minimapRight} onPan={panTo} /> : null}
    </div>
  )
})

/** The whole graph in a small box, with the visible part outlined. Click or drag in it to move the view. */
function Minimap({ layout, nodesById, view, size, right, onPan }) {
  const scale = Math.min(MINIMAP_WIDTH / Math.max(layout.width, 1), MINIMAP_HEIGHT / Math.max(layout.height, 1))
  const width = Math.max(layout.width * scale, 24)
  const height = Math.max(layout.height * scale, 24)
  const draggingRef = useRef(false)
  const move = (event) => {
    const rect = event.currentTarget.getBoundingClientRect()
    onPan((event.clientX - rect.left) / scale, (event.clientY - rect.top) / scale)
  }
  const stop = (event) => event.stopPropagation()
  return (
    <div
      className="absolute bottom-2 cursor-pointer overflow-hidden rounded-md border border-line bg-elevated shadow-popover"
      style={{ width, height, right }}
      onPointerDown={(event) => {
        event.stopPropagation()
        if (event.button !== 0) return
        draggingRef.current = true
        move(event)
        try {
          event.currentTarget.setPointerCapture(event.pointerId)
        } catch {
          // Without capture the drag still works while the pointer stays inside.
        }
      }}
      onPointerMove={(event) => {
        event.stopPropagation()
        if (!draggingRef.current) return
        if (!(event.buttons & 1)) draggingRef.current = false
        else move(event)
      }}
      onLostPointerCapture={() => {
        draggingRef.current = false
      }}
      onPointerUp={(event) => {
        event.stopPropagation()
        draggingRef.current = false
      }}
      onPointerCancel={() => {
        draggingRef.current = false
      }}
      onClick={stop}
      role="img"
      aria-label="Overview of the whole graph"
    >
      <MinimapCards layout={layout} nodesById={nodesById} scale={scale} width={width} height={height} />
      <svg className="pointer-events-none absolute left-0 top-0" width={width} height={height} aria-hidden>
        <rect
          x={(-view.x / view.k) * scale}
          y={(-view.y / view.k) * scale}
          width={(size.width / view.k) * scale}
          height={(size.height / view.k) * scale}
          fill="none"
          strokeWidth={1.5}
          style={{ stroke: 'var(--accent)' }}
        />
      </svg>
    </div>
  )
}

const MinimapCards = memo(function MinimapCards({ layout, nodesById, scale, width, height }) {
  return (
    <svg className="pointer-events-none absolute left-0 top-0" width={width} height={height} aria-hidden>
      {layout.nodes.map((box) => (
        <rect
          key={box.id}
          x={box.x * scale}
          y={box.y * scale}
          width={Math.max(box.width * scale, 1)}
          height={Math.max(box.height * scale, 1)}
          style={{ fill: stageColor(nodesById.get(box.id)?.stage) }}
        />
      ))}
    </svg>
  )
})

const World = memo(function World({ layout, nodesById, edgesById, focusSet, selectedId, matchSet, currentMatch, showAllLabels, onSelect, onHover }) {
  return (
    <>
      <EdgeLayer layout={layout} edgesById={edgesById} focusSet={focusSet} showAllLabels={showAllLabels} />
      {layout.nodes.map((box) => {
        const node = nodesById.get(box.id)
        if (!node) return null
        return (
          <NodeCard
            key={box.id}
            node={node}
            x={box.x}
            y={box.y}
            width={box.width}
            height={box.height}
            dim={Boolean(focusSet) && !focusSet.has(box.id)}
            selected={box.id === selectedId}
            matched={matchSet.has(box.id)}
            current={box.id === currentMatch}
            onSelect={onSelect}
            onHover={onHover}
          />
        )
      })}
    </>
  )
})

const EdgeLayer = memo(function EdgeLayer({ layout, edgesById, focusSet, showAllLabels }) {
  const prefix = useId().replace(/[^a-zA-Z0-9]/g, '')
  const routes = layout.edges
    .map((route) => ({ route, edge: edgesById.get(route.id) }))
    .filter(({ edge }) => edge)
    .map(({ route, edge }) => {
      const lit = Boolean(focusSet) && focusSet.has(edge.source) && focusSet.has(edge.target)
      return { route, edge, lit, dim: Boolean(focusSet) && !lit, secondary: Boolean(route.secondary) }
    })
  // Lit edges are drawn last so they sit on top.
  routes.sort((a, b) => Number(a.lit) - Number(b.lit))

  return (
    <svg className="pointer-events-none absolute left-0 top-0 overflow-visible" width={Math.max(layout.width, 1)} height={Math.max(layout.height, 1)} aria-hidden>
      <defs>
        <marker id={`${prefix}-arrow`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
          <path d="M0,0.8 L7.5,4 L0,7.2 z" style={{ fill: 'var(--faint)' }} />
        </marker>
        <marker id={`${prefix}-arrow-lit`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
          <path d="M0,0.8 L7.5,4 L0,7.2 z" style={{ fill: 'var(--accent)' }} />
        </marker>
      </defs>
      {routes.map(({ route, edge, lit, dim, secondary }) => (
        <path
          key={route.id}
          d={edgePath(route.points)}
          fill="none"
          strokeLinecap="round"
          strokeWidth={lit ? 2 : secondary ? 1 : edge.kind === 'reference' ? 1.2 : edge.kind === 'after' ? 1.6 : 1.4}
          strokeDasharray={edge.kind === 'reference' ? '5 4' : edge.kind === 'after' ? '0.5 4.5' : undefined}
          markerEnd={edge.kind === 'data' ? `url(#${prefix}-arrow${lit ? '-lit' : ''})` : undefined}
          style={{
            stroke: lit ? 'var(--accent)' : 'var(--faint)',
            // A secondary edge stays faint until its lineage is lit, so the tree reads first.
            opacity: lit ? 1 : dim ? (secondary ? 0.06 : 0.12) : secondary ? 0.25 : edge.bridged ? 0.4 : 0.6,
          }}
        />
      ))}
      {routes.map(({ route, edge, lit }) => {
        const text = edge.bridged ? 'through hidden jobs' : edge.label
        if (!text || !(lit || (showAllLabels && !focusSet))) return null
        const [x, y] = edgeMidpoint(route.points)
        return (
          <text
            key={`${route.id}-label`}
            x={x + 4}
            y={y}
            dominantBaseline="middle"
            className="text-[10px]"
            style={{ fill: lit ? 'var(--fg)' : 'var(--muted)', stroke: 'var(--canvas)', strokeWidth: 3, paintOrder: 'stroke', strokeLinejoin: 'round' }}
          >
            {text}
          </text>
        )
      })}
    </svg>
  )
})
