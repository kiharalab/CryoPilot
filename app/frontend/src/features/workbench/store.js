// The workbench panels of the open session, kept in step with the server.
// The server is the source of truth (app/server/workbench.py): this store
// holds its last known state, applies the changes other browsers and the
// modeling agent make, and reports what the user changes here. The Sequence
// and MSA panels keep their file and cursor here too.
import { create } from 'zustand'
import { api } from '../../lib/api'
import { useApp } from '../../store/app'
import { useDaq } from '../daq/store'
import { useViewerScene } from '../viewer/scene'
import { TABS, layerTweaks, needsReport, storedLayer, viewerPlan } from './state'

/** This browser tab, so it can tell its own changes from others' when they come back. */
export const CLIENT_ID = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
const REPORT_DELAY_MS = 600

export const useWorkbench = create(() => ({
  sessionId: null,
  /** The state as the server last sent it, with its revision; null until loaded. */
  stored: null,
  /** {root, path, chains?, cursor?: {record, index}} or null */
  sequence: null,
  /** {root, path, cursor?: {row, column}} or null */
  msa: null,
}))

// Not React state: bookkeeping of what this browser asked the viewer to load.
const inflight = new Map()
const tweakAfterLoad = new Set()
let focusDone = null
let lastReveal = 0
let daqPending = null
let reportTimer = 0

function sameSession(sessionId) {
  return sessionId && useWorkbench.getState().sessionId === sessionId
}

// ------------------------------------------------------------------ opening
/** Shows a FASTA file in the Sequence tab. */
export function openSequence(file) {
  useWorkbench.setState({ sequence: { root: file.root, path: file.path, chains: file.chains || null, cursor: null } })
  useApp.getState().setWorkbenchTab('sequence')
  scheduleReport()
}

/** Shows an alignment in the MSA tab. */
export function openAlignment(file) {
  useWorkbench.setState({ msa: { root: file.root, path: file.path, cursor: null } })
  useApp.getState().setWorkbenchTab('msa')
  scheduleReport()
}

export function setSequenceCursor(cursor) {
  const sequence = useWorkbench.getState().sequence
  if (sequence) useWorkbench.setState({ sequence: { ...sequence, cursor } })
  scheduleReport()
}

export function setMsaCursor(cursor) {
  const msa = useWorkbench.getState().msa
  if (msa) useWorkbench.setState({ msa: { ...msa, cursor } })
  scheduleReport()
}

// ----------------------------------------------------------------- applying
function applyViewer(target) {
  const scene = useViewerScene.getState()
  const plan = viewerPlan(target, scene.layers, inflight, focusDone)
  const show = useApp.getState().showInViewer
  const byKey = new Map((target?.layers || []).map((layer) => [layer.key, layer]))
  for (const request of plan.requests) {
    if (request.kind === 'level') scene.controller?.setVolume(request.key, { sigma: request.sigma })
    else show(request, { reveal: false })
  }
  for (const key of plan.loads) {
    inflight.set(key, byKey.get(key)?.url)
    tweakAfterLoad.add(key)
  }
  if (plan.focus) focusDone = plan.focus
}

async function applyDaq(panel, projectId) {
  const daq = useDaq.getState()
  if (!panel) {
    if (daq.shown) daq.setShown(null)
    return
  }
  daqPending = panel
  try {
    if (daq.projectId !== projectId || !daq.results?.some((result) => result.path === panel.path)) await daq.loadResults(projectId)
    const state = useDaq.getState()
    if (daqPending !== panel) return
    state.select(panel.path)
    state.setMetric(panel.metric || 'aa_mean')
    const result = state.results?.find((entry) => entry.path === panel.path)
    if (panel.shown && result) state.setShown(result, panel.metric || 'aa_mean')
    else if (!panel.shown && state.shown) state.setShown(null)
  } finally {
    if (daqPending === panel) daqPending = null
  }
}

/** Brings this browser to a stored state. `initial` is the first state of a session opened here. */
function applyState(state, { initial = false } = {}) {
  const app = useApp.getState()
  const projectId = app.project?.id
  if ('viewer' in state && state.viewer) applyViewer(state.viewer)
  if ('daq' in state && projectId) applyDaq(state.daq, projectId)
  useWorkbench.setState({ sequence: state.sequence || null, msa: state.msa || null })
  const reveal = Number(state.reveal || 0)
  if (initial) {
    if (TABS.includes(state.tab)) app.setWorkbenchTab(state.tab)
  } else if (reveal > lastReveal && TABS.includes(state.tab)) {
    app.setWorkbenchTab(state.tab)
  }
  lastReveal = Math.max(lastReveal, reveal)
}

/** A state from the server: from the event stream (with its origin) or a fetch. */
export function receiveState(sessionId, state, origin) {
  if (!sameSession(sessionId) || !state) return
  const stored = useWorkbench.getState().stored
  if (stored && Number(state.revision) <= Number(stored.revision)) return
  useWorkbench.setState({ stored: state })
  if (origin !== CLIENT_ID) applyState(state)
}

/** Fetches the session's state again, for example after the event stream reconnects. */
export async function refreshState(sessionId) {
  if (!sameSession(sessionId)) return
  try {
    const state = await api.workbench(sessionId)
    receiveState(sessionId, state, 'fetch')
  } catch {
    // the next event or reconnect tries again
  }
}

/** Starts following a session's panels (null: none). */
export async function openSession(sessionId) {
  if (useWorkbench.getState().sessionId === sessionId) return
  clearTimeout(reportTimer)
  inflight.clear()
  tweakAfterLoad.clear()
  focusDone = null
  lastReveal = 0
  // The Sequence and MSA files belong to the session; the viewer and DAQ tab may carry over.
  useWorkbench.setState({ sessionId, stored: null, sequence: null, msa: null })
  if (!sessionId) return
  let state
  try {
    state = await api.workbench(sessionId)
  } catch {
    return
  }
  if (!sameSession(sessionId)) return
  useWorkbench.setState({ stored: state })
  if (!state.revision) {
    // A session without a stored state keeps what the panels show now.
    scheduleReport(0)
    return
  }
  // A focus the agent asked for before this page opened is done once, after the layers load.
  applyState(state, { initial: true })
}

// ---------------------------------------------------------------- reporting
function localPanels() {
  const panels = {}
  const app = useApp.getState()
  const scene = useViewerScene.getState()
  const stored = useWorkbench.getState().stored
  const settled =
    scene.controller &&
    !inflight.size &&
    !app.viewerRequests.length &&
    !scene.layers.some((layer) => layer.status === 'loading')
  if (settled) {
    const sources = new Map((stored?.viewer?.layers || []).map((layer) => [layer.key, layer.source]))
    panels.viewer = {
      layers: scene.layers.map((layer) => storedLayer(layer, sources.get(layer.key) || 'user')).filter(Boolean),
      focus: scene.picked?.focus || null,
      selection: scene.picked?.selection || { count: 0, residues: [] },
    }
  }
  const daq = useDaq.getState()
  if (!daqPending && daq.projectId === app.project?.id && daq.results) {
    const path = daq.selected || daq.shown?.result?.path || null
    panels.daq = path ? { path, metric: daq.metric, shown: Boolean(daq.shown && daq.shown.result.path === path) } : null
  }
  const { sequence, msa } = useWorkbench.getState()
  panels.sequence = sequence
  panels.msa = msa
  if (TABS.includes(app.workbenchTab)) panels.tab = app.workbenchTab
  return panels
}

async function report() {
  const { sessionId, stored } = useWorkbench.getState()
  if (!sessionId || !stored) return
  const panels = localPanels()
  if (!needsReport(panels, stored)) return
  try {
    const state = await api.putWorkbench(sessionId, CLIENT_ID, panels)
    if (!sameSession(sessionId)) return
    const current = useWorkbench.getState().stored
    if (!current || Number(state.revision) >= Number(current.revision)) useWorkbench.setState({ stored: state })
  } catch {
    // reported again with the next change
  }
}

export function scheduleReport(delay = REPORT_DELAY_MS) {
  clearTimeout(reportTimer)
  reportTimer = window.setTimeout(report, delay)
}

/** Loads this browser asked for that have arrived, and the tweaks that wait for them. */
function sceneChanged() {
  const { layers } = useViewerScene.getState()
  const stored = useWorkbench.getState().stored
  const byKey = new Map((stored?.viewer?.layers || []).map((layer) => [layer.key, layer]))
  for (const layer of layers) {
    if (inflight.get(layer.key) === layer.url && layer.status !== 'loading') inflight.delete(layer.key)
    if (tweakAfterLoad.has(layer.key) && layer.status !== 'loading') {
      tweakAfterLoad.delete(layer.key)
      const target = byKey.get(layer.key)
      if (target && layer.status === 'ready') {
        const controller = useViewerScene.getState().controller
        for (const tweak of layerTweaks(target, layer)) {
          if (tweak.kind === 'level') controller?.setVolume(tweak.key, { sigma: tweak.sigma })
          else useApp.getState().showInViewer(tweak, { reveal: false })
        }
      }
    }
  }
  // A load that failed before it showed up (a bad URL) is not waited for.
  if (!useApp.getState().viewerRequests.length) {
    for (const key of [...inflight.keys()]) if (!layers.some((layer) => layer.key === key)) inflight.delete(key)
  }
  scheduleReport()
}

// ---------------------------------------------------------------- snapshots
/** Answers the agent's snapshot request with a picture of this browser's viewer. */
export async function answerSnapshot(sessionId, requestId) {
  if (!sameSession(sessionId)) return
  const controller = useViewerScene.getState().controller
  try {
    if (!controller) throw new Error('The Viewer tab has not been opened in this browser.')
    const image = await controller.capture()
    await api.sendSnapshot(sessionId, requestId, { image })
  } catch (err) {
    await api.sendSnapshot(sessionId, requestId, { error: err?.message || String(err) }).catch(() => {})
  }
}

// ------------------------------------------------------------------ wiring
let started = false

/** Follows the open session and the panels; call once when the workspace mounts. */
export function startWorkbenchSync() {
  if (started) return () => {}
  started = true
  const sessionOf = (state) => (state.view.name === 'session' ? state.view.sessionId : null)
  openSession(sessionOf(useApp.getState()))
  const unsubscribers = [
    useApp.subscribe((state, previous) => {
      const id = sessionOf(state)
      if (id !== sessionOf(previous)) openSession(id)
      else if (state.workbenchTab !== previous.workbenchTab) scheduleReport()
      // The viewer drains its queue: a load that left the queue may now be settled.
      else if (state.viewerRequests !== previous.viewerRequests && !state.viewerRequests.length) scheduleReport()
    }),
    useViewerScene.subscribe((state, previous) => {
      if (state.layers !== previous.layers) sceneChanged()
      else if (state.picked !== previous.picked) scheduleReport()
      if (state.controller && !previous.controller) scheduleReport()
    }),
    useDaq.subscribe((state, previous) => {
      if (state.selected !== previous.selected || state.metric !== previous.metric || state.shown !== previous.shown || state.results !== previous.results) {
        scheduleReport()
      }
    }),
  ]
  return () => {
    started = false
    unsubscribers.forEach((unsubscribe) => unsubscribe())
  }
}
