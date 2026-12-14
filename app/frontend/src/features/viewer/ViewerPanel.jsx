// Mol* in the workbench. The viewer starts the first time the panel is shown
// with a size, then stays alive while hidden so a scene survives tab
// switches. Maps and models arrive as requests through the store
// (showInViewer), or as files dropped on the canvas, and become keyed layers
// listed over the canvas.
import { useEffect, useId, useRef, useState, useSyncExternalStore } from 'react'
import { Box, Camera, ChartSpline, ChevronDown, CircleAlert, Eye, EyeOff, Globe, Layers, Scan, ScanLine, Settings2, SlidersHorizontal, Trash2, X } from 'lucide-react'
import { useApp } from '../../store/app'
import { cx } from '../../lib/cx'
import {
  Button,
  ConfirmDialog,
  EmptyState,
  Field,
  IconButton,
  Input,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Segmented,
  Spinner,
  Switch,
  Tip,
} from '../../components/ui'
import { DaqDock } from '../daq/DaqDock'
import { DAQ_MODEL_KEY } from '../daq/actions'
import { useDaq } from '../daq/store'
import {
  MAP_COLORS,
  MAP_NEUTRAL,
  MODEL_COLOR_OPTIONS,
  MODEL_STYLE_OPTIONS,
  ZONE_RADIUS,
  colorToHex,
  createController,
  createViewer,
  entryRequest,
  parseEntryId,
  readCssVariable,
} from './molstar'
import { publishController, publishLayers, publishPicked } from './scene'
import './viewer.css'

const EMPTY_SNAPSHOT = { layers: [], activity: null, controls: false, slab: 100, picked: { focus: null, selection: { count: 0, residues: [] } } }
const subscribeNothing = () => () => {}
const emptySnapshot = () => EMPTY_SNAPSHOT

function errorToast(err) {
  return { title: err.title || err.message || 'The viewer hit an error', description: err.detail || undefined, tone: 'error' }
}

/** The start-up error as a sentence, with the WebGL advice only when WebGL is the cause. */
function startFailure(message) {
  const text = String(message || '').trim() || 'Reload the page to try again.'
  const sentence = `${text.charAt(0).toUpperCase()}${text.slice(1)}${/[.!?]$/.test(text) ? '' : '.'}`
  return /webgl|context/i.test(text) ? `${sentence} Check that WebGL is turned on in this browser, then reload the page.` : sentence
}

export function ViewerPanel({ active }) {
  const frameRef = useRef(null)
  const hostRef = useRef(null)
  const viewerRef = useRef(null)
  const controllerRef = useRef(null)
  const startedRef = useRef(false)
  const unmountedRef = useRef(false)
  const [controller, setController] = useState(null)
  const [phase, setPhase] = useState('idle')
  const [failure, setFailure] = useState('')
  const [hasSize, setHasSize] = useState(false)
  const [entryOpen, setEntryOpen] = useState(false)
  const theme = useApp((state) => state.resolvedTheme)
  const requests = useApp((state) => state.viewerRequests)
  const toast = useApp((state) => state.toast)
  const setWorkbenchTab = useApp((state) => state.setWorkbenchTab)

  const snapshot = useSyncExternalStore(controller ? controller.subscribe : subscribeNothing, controller ? controller.getSnapshot : emptySnapshot)
  const { layers, activity, controls, slab, picked } = snapshot

  useEffect(() => {
    unmountedRef.current = false
    return () => {
      unmountedRef.current = true
      controllerRef.current?.dispose()
      controllerRef.current = null
      try {
        viewerRef.current?.dispose()
      } catch {
        // Mol* may already be gone with its host element
      }
      viewerRef.current = null
      publishLayers([])
      publishController(null)
    }
  }, [])

  // Track the frame's size: start Mol* once it has one, and keep the canvas fitted.
  useEffect(() => {
    const element = frameRef.current
    let frame = 0
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setHasSize(width > 0 && height > 0)
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => viewerRef.current?.handleResize())
    })
    observer.observe(element)
    return () => {
      observer.disconnect()
      cancelAnimationFrame(frame)
    }
  }, [])

  useEffect(() => {
    if (startedRef.current || !active || !hasSize) return
    startedRef.current = true
    setPhase('starting')
    createViewer(hostRef.current, { background: readCssVariable('--viewer-bg') || undefined })
      .then((viewer) => {
        if (unmountedRef.current) {
          viewer.dispose()
          return
        }
        viewerRef.current = viewer
        const created = createController(viewer.plugin, window.molstar.lib, {
          onError: (err) => useApp.getState().toast(errorToast(err)),
        })
        controllerRef.current = created
        setController(created)
        publishController(created)
        setPhase('ready')
      })
      .catch((err) => {
        if (unmountedRef.current) return
        setFailure(err?.message || String(err))
        setPhase('error')
      })
  }, [active, hasSize])

  useEffect(() => {
    controller?.setBackground(readCssVariable('--viewer-bg'))
  }, [controller, theme])

  // Requests wait in the store until the viewer is ready, then run in order.
  useEffect(() => {
    if (!controller || !requests.length) return
    for (const request of useApp.getState().takeViewerRequests()) {
      controller.run(request).catch((err) => toast(errorToast(err)))
    }
  }, [controller, requests, toast])

  useEffect(() => {
    publishLayers(layers)
  }, [layers])

  useEffect(() => {
    if (picked) publishPicked(picked)
  }, [picked])

  const daqModelReady = layers.some((layer) => layer.key === DAQ_MODEL_KEY && layer.status === 'ready')
  const run = (promise) => Promise.resolve(promise).catch((err) => toast(errorToast(err)))

  return (
    <div className="@container flex h-full min-h-0 flex-col">
      {controls ? (
        <div className="flex h-9 shrink-0 items-center gap-2 border-b border-line pl-3 pr-1.5">
          <SlidersHorizontal size={14} strokeWidth={1.75} className="text-muted" />
          <span className="text-sm text-muted">Mol* controls</span>
          <Button size="sm" variant="ghost" className="ml-auto" onClick={() => controller.setControls(false)}>
            Done
          </Button>
        </div>
      ) : null}
      <div ref={frameRef} className="relative isolate min-h-0 flex-1 overflow-hidden bg-[var(--viewer-bg)]">
        <div ref={hostRef} className="molstar-host" data-chrome={controls ? 'full' : 'simple'} />
        {phase === 'ready' && !controls ? (
          <>
            <LayerList layers={layers} controller={controller} onError={(err) => toast(errorToast(err))} />
            <Toolbar
              layers={layers}
              slab={slab}
              controller={controller}
              entryOpen={entryOpen}
              setEntryOpen={setEntryOpen}
              run={run}
            />
            {!layers.length && !activity ? (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-8">
                <p className="pointer-events-auto max-w-xs text-center text-sm text-muted">
                  Open a map from <InlineLink onClick={() => setWorkbenchTab('maps')}>Maps</InlineLink>, a model from{' '}
                  <InlineLink onClick={() => setWorkbenchTab('files')}>Files</InlineLink>, or a{' '}
                  <InlineLink onClick={() => setEntryOpen(true)}>PDB or EMDB entry</InlineLink>.
                </p>
              </div>
            ) : null}
            {activity ? (
              <div
                role="status"
                className="pointer-events-none absolute bottom-3 left-3 z-10 flex max-w-[calc(100%-24px)] items-center gap-2 rounded-full border border-line bg-elevated/90 py-1 pl-2.5 pr-3 text-xs text-muted shadow-popover backdrop-blur-sm"
              >
                <Spinner size={12} />
                <span className="truncate">{activity}</span>
              </div>
            ) : null}
          </>
        ) : null}
        {(phase === 'starting' || phase === 'idle') && active && hasSize ? (
          <div className="absolute inset-0 flex items-center justify-center gap-2 text-sm text-muted">
            <Spinner />
            Starting the viewer
          </div>
        ) : null}
        {phase === 'error' ? (
          <div className="absolute inset-0 bg-canvas">
            <EmptyState icon={CircleAlert} title="The 3D viewer could not start">
              {startFailure(failure)}
            </EmptyState>
          </div>
        ) : null}
      </div>
      {daqModelReady ? <DaqDock /> : null}
    </div>
  )
}

function InlineLink({ onClick, children }) {
  return (
    <button type="button" onClick={onClick} className="font-medium text-fg underline decoration-line-strong underline-offset-2 hover:decoration-fg">
      {children}
    </button>
  )
}

// ------------------------------------------------------------- toolbar
function Toolbar({ layers, slab, controller, entryOpen, setEntryOpen, run }) {
  const [confirm, setConfirm] = useState(false)
  const empty = !layers.length
  const imageName = layers.find((layer) => layer.visible)?.label || 'cryopilot-view'
  return (
    <>
      <div className="absolute right-3 top-3 z-10 flex items-center gap-0.5 rounded-xl border border-line bg-elevated/90 p-0.5 shadow-popover backdrop-blur-sm">
        <OpenEntry open={entryOpen} onOpenChange={setEntryOpen} />
        <IconButton icon={Scan} label="Reset view" size="sm" disabled={empty} onClick={() => controller.resetCamera()} />
        <SlabControl slab={slab} controller={controller} disabled={empty} />
        <IconButton icon={Camera} label="Save image" size="sm" disabled={empty} onClick={() => run(controller.screenshot(imageName))} />
        <IconButton icon={Trash2} label="Clear viewer" size="sm" disabled={empty} onClick={() => setConfirm(true)} />
        <span aria-hidden className="mx-0.5 h-4 w-px bg-line" />
        <IconButton icon={SlidersHorizontal} label="Mol* controls" size="sm" onClick={() => controller.setControls(true)} />
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Clear the viewer?"
        description="Every map and model leaves the viewer. Their files are not touched."
        confirmLabel="Clear"
        onConfirm={() => {
          setConfirm(false)
          run(controller.clear())
        }}
      />
    </>
  )
}

/** How much of the scene's depth is drawn, around the point the camera turns about. */
function SlabControl({ slab, controller, disabled }) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const on = slab < 100
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <Tip label="Slab">
        <PopoverTrigger asChild>
          <IconButton icon={ScanLine} label="Slab" size="sm" tooltip={false} active={open || on} disabled={disabled} />
        </PopoverTrigger>
      </Tip>
      <PopoverContent align="end" className="w-64 p-3">
        <div className="mb-2 flex items-center justify-between">
          <label htmlFor={id} className="text-sm font-medium text-fg">
            Slab
          </label>
          <Button size="sm" variant="ghost" disabled={!on} onClick={() => controller.setSlab(100)}>
            Show all
          </Button>
        </div>
        <div className="flex items-center gap-2">
          <input
            id={id}
            type="range"
            className="viewer-range w-full"
            min={2}
            max={100}
            step={1}
            value={slab}
            aria-valuetext={`${slab} percent of the depth`}
            onChange={(event) => controller.setSlab(Number(event.target.value))}
          />
          <span className="w-10 text-right text-xs tabular-nums text-muted">{slab}%</span>
        </div>
        <p className="mt-2 text-xs text-muted">The share of the scene's depth drawn around the centre of view. Focus a residue to move the centre.</p>
      </PopoverContent>
    </Popover>
  )
}

function OpenEntry({ open, onOpenChange }) {
  const showInViewer = useApp((state) => state.showInViewer)
  const [text, setText] = useState('')
  const [error, setError] = useState('')

  const submit = (event) => {
    event.preventDefault()
    const entry = parseEntryId(text)
    if (!entry) {
      setError('Enter a PDB ID such as 8G3K or an EMDB ID such as EMD-29700.')
      return
    }
    showInViewer(entryRequest(entry))
    setText('')
    setError('')
    onOpenChange(false)
  }

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next)
        if (!next) setError('')
      }}
    >
      <Tip label="Open a PDB or EMDB entry">
        <PopoverTrigger asChild>
          <IconButton icon={Globe} label="Open a PDB or EMDB entry" size="sm" tooltip={false} active={open} />
        </PopoverTrigger>
      </Tip>
      <PopoverContent align="end" className="w-72 p-3">
        <form onSubmit={submit} className="space-y-3">
          <Field label="PDB or EMDB ID" error={error}>
            {({ id }) => (
              <Input
                id={id}
                autoFocus
                mono
                value={text}
                invalid={Boolean(error)}
                placeholder="8G3K or EMD-29700"
                autoComplete="off"
                spellCheck={false}
                onChange={(event) => {
                  setText(event.target.value)
                  if (error) setError('')
                }}
              />
            )}
          </Field>
          <div className="flex justify-end">
            <Button type="submit" variant="primary" size="sm" disabled={!text.trim()}>
              Open
            </Button>
          </div>
        </form>
      </PopoverContent>
    </Popover>
  )
}

// -------------------------------------------------------------- layers
function LayerList({ layers, controller, onError }) {
  const [open, setOpen] = useState(true)
  if (!layers.length) return null
  const hasModel = layers.some((layer) => layer.kind === 'structure' && layer.status === 'ready' && layer.visible)
  // Beside the toolbar while that leaves room for the level slider; under it in a narrow panel.
  return (
    <div className="absolute left-3 top-3 z-10 flex max-h-[calc(100%-24px)] w-[276px] max-w-[calc(100%-196px)] flex-col overflow-hidden rounded-xl border border-line bg-elevated/90 shadow-popover backdrop-blur-sm @max-[480px]:top-[54px] @max-[480px]:max-h-[calc(100%-66px)] @max-[480px]:max-w-[calc(100%-24px)]">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex h-8 shrink-0 items-center gap-2 px-2.5 text-sm text-fg hover:bg-hover/60"
      >
        <Layers size={14} strokeWidth={1.75} className="text-muted" />
        <span className="font-medium">Layers</span>
        <span className="text-xs text-faint">{layers.length}</span>
        <ChevronDown size={14} strokeWidth={1.75} className={cx('ml-auto text-muted transition-transform', !open && '-rotate-90')} />
      </button>
      {open ? (
        <ul className="min-h-0 overflow-y-auto border-t border-line p-1">
          {layers.map((layer) => (
            <LayerRow key={layer.key} layer={layer} controller={controller} hasModel={hasModel} onError={onError} />
          ))}
        </ul>
      ) : null}
    </div>
  )
}

function LayerRow({ layer, controller, hasModel, onError }) {
  const dockHidden = useDaq((state) => state.dockHidden)
  const hideDock = useDaq((state) => state.hideDock)
  const [more, setMore] = useState(false)
  const ready = layer.status === 'ready'
  const safely = (promise) => Promise.resolve(promise).catch(onError)

  return (
    <li className="group rounded-lg px-1 py-0.5">
      <div className="flex h-7 items-center gap-1">
        <IconButton
          icon={layer.visible ? Eye : EyeOff}
          label={layer.visible ? 'Hide' : 'Show'}
          aria-label={`${layer.visible ? 'Hide' : 'Show'} ${layer.label}`}
          size="xs"
          disabled={!ready}
          onClick={() => safely(controller.setVisible(layer.key, !layer.visible))}
        />
        {layer.kind === 'volume' ? (
          <ColorSwatch layer={layer} controller={controller} />
        ) : (
          <span className="flex h-6 w-6 shrink-0 items-center justify-center text-muted">
            <Box size={13} strokeWidth={1.75} />
          </span>
        )}
        <span className={cx('min-w-0 flex-1 truncate text-sm', layer.visible ? 'text-fg' : 'text-faint')} title={layer.label}>
          {layer.label}
        </span>
        {layer.status === 'loading' ? <Spinner size={13} className="mx-1 shrink-0" /> : null}
        {layer.key === DAQ_MODEL_KEY && ready && dockHidden ? (
          <IconButton icon={ChartSpline} label="Show the DAQ profile" size="xs" onClick={() => hideDock(false)} />
        ) : null}
        {ready ? (
          <IconButton
            icon={Settings2}
            label={more ? 'Fewer settings' : 'More settings'}
            aria-label={`${more ? 'Fewer' : 'More'} settings for ${layer.label}`}
            aria-expanded={more}
            size="xs"
            active={more}
            onClick={() => setMore(!more)}
          />
        ) : null}
        <IconButton
          icon={X}
          label="Remove"
          aria-label={`Remove ${layer.label}`}
          size="xs"
          className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
          onClick={() => safely(controller.remove(layer.key))}
        />
      </div>
      {layer.kind === 'volume' && ready ? <VolumeControls layer={layer} controller={controller} more={more} hasModel={hasModel} onError={onError} /> : null}
      {layer.kind === 'structure' && ready ? <StructureControls layer={layer} controller={controller} more={more} safely={safely} /> : null}
    </li>
  )
}

/** A small native select for the layer list. */
function LayerSelect({ label, value, options, onChange }) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className="h-7 w-full min-w-0 appearance-none rounded-md border border-line bg-canvas bg-no-repeat pl-2 pr-6 text-xs text-fg focus:border-accent focus:outline-none"
      style={{
        backgroundImage:
          "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238a929c' stroke-width='2'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E\")",
        backgroundPosition: 'right 6px center',
      }}
    >
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  )
}

/** A labelled switch on one line of the layer list. */
function LayerSwitch({ label, checked, disabled, onChange, title }) {
  const id = useId()
  return (
    <span className="inline-flex items-center gap-1.5" title={title}>
      <Switch id={id} checked={checked} disabled={disabled} label={label} onCheckedChange={onChange} />
      <label htmlFor={id} className={cx('text-xs', disabled ? 'text-faint' : 'text-muted')}>
        {label}
      </label>
    </span>
  )
}

function StructureControls({ layer, controller, more, safely }) {
  const colorOptions = MODEL_COLOR_OPTIONS.filter((option) => layer.colorModes.includes(option.value))
  return (
    <div className="space-y-1.5 pb-1 pl-8 pr-1 pt-0.5">
      <div className="grid grid-cols-2 gap-1.5">
        <LayerSelect
          label={`Style of ${layer.label}`}
          value={layer.style}
          options={MODEL_STYLE_OPTIONS}
          onChange={(style) => safely(controller.setStructureStyle(layer.key, style))}
        />
        <LayerSelect
          label={`Colour of ${layer.label}`}
          value={layer.colorMode}
          options={colorOptions}
          onChange={(mode) => safely(controller.setStructureColor(layer.key, mode))}
        />
      </div>
      {layer.colorMode === 'daq' ? <ScaleLegend domain={layer.daqDomain} name="DAQ" from="var(--daq-neg)" to="var(--daq-pos)" /> : null}
      {layer.colorMode === 'bfactor' && layer.bDomain ? (
        <ScaleLegend domain={layer.bDomain} name="B-factor" from="var(--daq-pos)" to="var(--daq-neg)" />
      ) : null}
      {more ? <ModelParts layer={layer} controller={controller} safely={safely} /> : null}
    </div>
  )
}

function ModelParts({ layer, controller, safely }) {
  const shown = layer.chains.filter((chain) => chain.visible)
  const toggle = (chain) => {
    const ids = chain.visible ? shown.filter((entry) => entry.id !== chain.id).map((entry) => entry.id) : [...shown.map((entry) => entry.id), chain.id]
    safely(controller.showChains(layer.key, ids))
  }
  return (
    <div className="space-y-1.5 pt-0.5">
      {layer.chains.length > 1 ? (
        <div>
          <div className="flex h-5 items-center justify-between">
            <span className="text-xs text-muted">Chains</span>
            {shown.length < layer.chains.length ? (
              <button type="button" className="text-xs font-medium text-fg hover:underline" onClick={() => safely(controller.showChains(layer.key, null))}>
                Show all
              </button>
            ) : null}
          </div>
          <div role="group" aria-label={`Chains of ${layer.label}`} className="flex max-h-20 flex-wrap gap-1 overflow-y-auto">
            {layer.chains.map((chain) => {
              const last = chain.visible && shown.length === 1
              return (
                <button
                  key={chain.id}
                  type="button"
                  aria-pressed={chain.visible}
                  aria-label={`Chain ${chain.id}`}
                  title={last ? 'At least one chain stays shown' : `${chain.visible ? 'Hide' : 'Show'} chain ${chain.id}`}
                  disabled={last}
                  onClick={() => toggle(chain)}
                  className={cx(
                    'h-6 min-w-6 rounded-md border px-1.5 font-mono text-xs transition-colors disabled:cursor-default',
                    chain.visible ? 'border-line-strong bg-subtle text-fg' : 'border-dashed border-line text-faint hover:text-fg',
                  )}
                >
                  {chain.id}
                </button>
              )
            })}
          </div>
        </div>
      ) : null}
      {layer.partGroups.length ? (
        <div className="flex flex-wrap gap-x-4 gap-y-1">
          {layer.partGroups.includes('ligands') ? (
            <LayerSwitch label="Ligands" checked={layer.parts.ligands} onChange={(on) => safely(controller.setParts(layer.key, { ligands: on }))} />
          ) : null}
          {layer.partGroups.includes('waters') ? (
            <LayerSwitch label="Waters" checked={layer.parts.waters} onChange={(on) => safely(controller.setParts(layer.key, { waters: on }))} />
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

/** A colour scale from `from` at the domain's low end to `to` at its high end. */
function ScaleLegend({ domain, name, from, to }) {
  const [low, high] = domain
  const format = (value) => (value < 0 ? `−${Math.abs(value)}` : String(value))
  const middle = low < 0 && high > 0 ? 0 : round1((low + high) / 2)
  return (
    <div role="img" className="min-w-0 flex-1" aria-label={`${name} colour scale from ${low} to ${high}`}>
      <div className="h-1.5 rounded-full" style={{ background: `linear-gradient(90deg, ${from}, var(--daq-model-mid), ${to})` }} />
      <div className="mt-0.5 flex justify-between text-2xs tabular-nums text-muted">
        <span>{format(low)}</span>
        <span>{format(middle)}</span>
        <span>{format(high)}</span>
      </div>
    </div>
  )
}

function round1(value) {
  return Math.round(value * 10) / 10
}

function formatSigma(value) {
  if (!Number.isFinite(value)) return ''
  return Math.abs(value * 10 - Math.round(value * 10)) < 1e-6 ? value.toFixed(1) : value.toFixed(2)
}

function VolumeControls({ layer, controller, more, hasModel, onError }) {
  const id = useId()
  const [low, high] = layer.range || [0, 10]
  const absolute = layer.stats ? layer.stats.mean + layer.sigma * layer.stats.sigma : null
  const set = (patch) => Promise.resolve(controller.setVolume(layer.key, patch)).catch(onError)
  return (
    <div className="grid grid-cols-[46px_minmax(0,1fr)_54px] items-center gap-x-2 gap-y-0.5 pb-1 pl-8 pr-1">
      <label htmlFor={`${id}-level`} className="text-xs text-muted">
        Level
      </label>
      <input
        id={`${id}-level`}
        type="range"
        className="viewer-range w-full"
        min={low}
        max={high}
        step={0.1}
        value={layer.sigma}
        aria-valuetext={`${formatSigma(layer.sigma)} sigma`}
        onChange={(event) => set({ sigma: Number(event.target.value) })}
      />
      <SigmaInput
        value={layer.sigma}
        label="Level in sigma"
        title={absolute === null ? undefined : `Absolute level ${absolute.toPrecision(3)}`}
        onCommit={(sigma) => set({ sigma })}
      />
      <label htmlFor={`${id}-opacity`} className="text-xs text-muted">
        Opacity
      </label>
      <input
        id={`${id}-opacity`}
        type="range"
        className="viewer-range w-full"
        min={0.05}
        max={1}
        step={0.05}
        value={layer.opacity}
        aria-valuetext={`${Math.round(layer.opacity * 100)} percent`}
        onChange={(event) => set({ opacity: Number(event.target.value) })}
      />
      <span className="pr-1 text-right text-xs tabular-nums text-muted">{Math.round(layer.opacity * 100)}%</span>
      {more ? (
        <>
          <span className="text-xs text-muted">Style</span>
          <div className="col-span-2 py-0.5">
            <Segmented
              size="sm"
              ariaLabel={`Style of ${layer.label}`}
              value={layer.style}
              onChange={(style) => set({ style })}
              options={[
                { value: 'surface', label: 'Surface' },
                { value: 'mesh', label: 'Mesh' },
              ]}
            />
          </div>
          <div className="col-span-3 py-0.5">
            <LayerSwitch
              label="Only near the models"
              checked={layer.zone.on}
              disabled={!hasModel && !layer.zone.on}
              title={hasModel ? 'Draw the map only within a distance of the visible models' : 'Open or show a model to cut the map around it'}
              onChange={(on) => set({ zone: { on } })}
            />
          </div>
          {layer.zone.on ? <ZoneRadius id={`${id}-zone`} radius={layer.zone.radius} onCommit={(radius) => set({ zone: { radius } })} /> : null}
          <div className="col-span-3 py-0.5">
            <LayerSwitch
              label="Second level"
              checked={Boolean(layer.outer)}
              title="A see-through surface at a lower level, for weak density around the main surface"
              onChange={(on) => set({ outer: on ? { sigma: Math.max(low, round1(layer.sigma - 1)) } : null })}
            />
          </div>
          {layer.outer ? (
            <>
              <label htmlFor={`${id}-outer`} className="text-xs text-muted">
                Lower
              </label>
              <input
                id={`${id}-outer`}
                type="range"
                className="viewer-range w-full"
                min={low}
                max={high}
                step={0.1}
                value={layer.outer.sigma}
                aria-valuetext={`${formatSigma(layer.outer.sigma)} sigma`}
                onChange={(event) => set({ outer: { sigma: Number(event.target.value) } })}
              />
              <SigmaInput value={layer.outer.sigma} label="Second level in sigma" onCommit={(sigma) => set({ outer: { sigma } })} />
            </>
          ) : null}
        </>
      ) : null}
    </div>
  )
}

/** The zone's distance: the slider moves freely and the map is cut again when it is let go. */
function ZoneRadius({ id, radius, onCommit }) {
  const [draft, setDraft] = useState(null)
  const value = draft ?? radius
  const commit = () => {
    if (draft !== null && draft !== radius) onCommit(draft)
    setDraft(null)
  }
  return (
    <>
      <label htmlFor={id} className="text-xs text-muted">
        Within
      </label>
      <input
        id={id}
        type="range"
        className="viewer-range w-full"
        min={ZONE_RADIUS.min}
        max={ZONE_RADIUS.max}
        step={0.5}
        value={value}
        aria-valuetext={`${value} ångström`}
        onChange={(event) => setDraft(Number(event.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
      />
      <span className="pr-1 text-right text-xs tabular-nums text-muted">{value} Å</span>
    </>
  )
}

/** The level as an editable number; Enter or leaving the field applies it. */
function SigmaInput({ value, onCommit, title, label }) {
  const [draft, setDraft] = useState(null)
  const commit = () => {
    if (draft === null) return
    const parsed = parseFloat(draft.replace('−', '-'))
    if (Number.isFinite(parsed)) onCommit(parsed)
    setDraft(null)
  }
  return (
    <label
      title={title}
      className="flex h-6 items-center justify-end gap-0.5 rounded-md border border-transparent px-1 text-xs tabular-nums text-fg hover:border-line focus-within:border-accent"
    >
      <input
        value={draft ?? formatSigma(value)}
        inputMode="decimal"
        aria-label={label}
        className="w-9 bg-transparent text-right outline-none"
        onFocus={(event) => event.target.select()}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            commit()
            event.currentTarget.blur()
          } else if (event.key === 'Escape') {
            setDraft(null)
            event.currentTarget.blur()
          }
        }}
      />
      <span className="text-muted">σ</span>
    </label>
  )
}

function ColorSwatch({ layer, controller }) {
  const [open, setOpen] = useState(false)
  const options = [...MAP_COLORS, MAP_NEUTRAL]
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label={`Colour of ${layer.label}`}
          className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md hover:bg-hover"
        >
          <span className="h-3 w-3 rounded-full ring-1 ring-inset ring-fg/15" style={{ backgroundColor: colorToHex(layer.color) }} />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="p-1.5">
        <div role="radiogroup" aria-label="Map colour" className="grid grid-cols-4 gap-1">
          {options.map((option) => {
            const selected = option.value === layer.color
            return (
              <button
                key={option.value}
                type="button"
                role="radio"
                aria-checked={selected}
                aria-label={option.name}
                title={option.name}
                onClick={() => {
                  controller.setVolume(layer.key, { color: option.value })
                  setOpen(false)
                }}
                className="flex h-7 w-7 items-center justify-center rounded-md hover:bg-hover"
              >
                <span
                  className={cx('h-4 w-4 rounded-full', selected && 'ring-2 ring-accent ring-offset-2 ring-offset-elevated')}
                  style={{ backgroundColor: colorToHex(option.value) }}
                />
              </button>
            )
          })}
        </div>
      </PopoverContent>
    </Popover>
  )
}
