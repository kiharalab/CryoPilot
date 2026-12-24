// The workbench panels of the open session, kept in step with the server.
// The server is the source of truth (app/server/workbench.py): this store
// holds its last known state, applies the changes other browsers and the
// modeling agent make, and reports what the user changes here. The Sequence
// and MSA panels keep their file and cursor here too.
import { create } from 'zustand'
import { api } from '../../lib/api.js'
import { useApp } from '../../store/app.js'
import { currentResult, useDaq } from '../daq/store.js'
import { useViewerScene } from '../viewer/scene.js'
import { TABS, layerTweaks, needsReport, storedLayer, viewerPlan } from './state.js'
import { initialTabs, savedLayout } from './tabs.js'
import { readJSON, writeJSON } from '../../lib/storage.js'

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
let opening = null
let daqPending = null
let reportTimer = 0
let retryTimer = 0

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
    if (state.projectId !== projectId || state.selected !== daq.selected) return
    state.select(panel.follow_latest ? null : panel.path)
    state.setMetric(panel.metric || 'aa_mean')
    const result = state.results?.find((entry) => entry.path === panel.path)
    if (panel.shown && result) state.setShown(result, panel.metric || 'aa_mean')
    else if (!panel.shown && state.shown) state.setShown(null)
  } finally {
    if (daqPending === panel) daqPending = null
  }
}

/** Restore a tool on first visit without expanding a hidden workbench. Only a
 * new agent reveal can add a tab to an existing layout. */
function applyState(state, initial) {
  const app = useApp.getState()
  const projectId = app.project?.id
  if ('viewer' in state && state.viewer) applyViewer(state.viewer)
  if ('daq' in state && projectId && !(initial && useDaq.getState().selected)) applyDaq(state.daq, projectId)
  // Switching away during the report debounce can leave the server one file
  // behind. Keep the local file until the server has a newer revision.
  if (initial?.revision !== state.revision) {
    const current = useWorkbench.getState()
    useWorkbench.setState({
      sequence: initial && current.sequence !== initial.sequence ? current.sequence : state.sequence || null,
      msa: initial && current.msa !== initial.msa ? current.msa : state.msa || null,
    })
  } else {
    scheduleReport()
  }
  const reveal = Number(state.reveal || 0)
  if (TABS.includes(state.tab)) {
    // A slow fetch must not undo a tab the user just opened or closed.
    if (initial?.firstVisit && app.workbenchTabs === initial.tabs) {
      useApp.setState(initialTabs(state.tab))
    } else if (!initial?.firstVisit && reveal > lastReveal && (!initial || lastReveal != null)) {
      app.revealTool(state.tab)
    }
  }
  lastReveal = Math.max(lastReveal, reveal)
}

/** A state from the server: from the event stream (with its origin) or a fetch. */
export function receiveState(sessionId, state, origin) {
  if (!sameSession(sessionId) || !state) return
  const stored = useWorkbench.getState().stored
  if (stored && Number(state.revision) <= Number(stored.revision)) return
  useWorkbench.setState({ stored: state })
  if (!state.revision) scheduleReport(0)
  else if (origin !== CLIENT_ID) applyState(state, !stored && origin === 'fetch' ? opening : null)
}

/** Fetches the session's state again, for example after the event stream reconnects. */
export async function refreshState(sessionId) {
  if (!sameSession(sessionId)) return
  const visit = opening
  try {
    const state = await api.workbench(sessionId)
    if (visit === opening) receiveState(sessionId, state, 'fetch')
  } catch (err) {
    if (visit === opening && (!err.status || err.status >= 500)) {
      clearTimeout(retryTimer)
      retryTimer = window.setTimeout(() => refreshState(sessionId), 4000)
    }
  }
}

/** Starts following a session's panels (null: none). */
export function openSession(sessionId, saved) {
  clearTimeout(reportTimer)
  clearTimeout(retryTimer)
  inflight.clear()
  tweakAfterLoad.clear()
  focusDone = null
  lastReveal = saved ? saved.reveal ?? null : 0
  daqPending = null
  const { workbenchOpen, workbenchTab } = useApp.getState()
  const layout = saved?.layout ?? { ...initialTabs(), workbenchOpen: workbenchOpen || !workbenchTab }
  const { sequence = null, msa = null, revision } = saved ?? {}
  opening = { firstVisit: !saved, tabs: layout.workbenchTabs, revision, sequence, msa }
  // Invalidate the old controller immediately. React disposes it on the keyed remount.
  useWorkbench.setState({ sessionId, stored: null, sequence, msa })
  useViewerScene.setState(useViewerScene.getInitialState())
  useDaq.getState().reset()
  useApp.setState({ ...layout, daqFocusPath: null, mapFocus: null, viewerRequests: [], closedTabs: saved?.closedTabs || [] })
  if (sessionId) return refreshState(sessionId)
}

// ---------------------------------------------------------------- reporting
function localPanels(app) {
  const panels = {}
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
    const displayed = currentResult(daq.results, daq.selected)
    const path = displayed?.path ?? daq.selected
    const shown = daq.shown
    panels.daq = path ? {
      path, metric: daq.metric, follow_latest: !daq.selected,
      shown: !!displayed && shown?.result.path === path && shown.result.modified === displayed.modified &&
        shown.metric === daq.metric && scene.layers.some((layer) => layer.key === 'daq-model' && layer.visible !== false && layer.status === 'ready'),
    } : null
  }
  const { sequence, msa } = useWorkbench.getState()
  panels.sequence = sequence
  panels.msa = msa
  if (TABS.includes(app.workbenchTab)) panels.tab = app.workbenchTab
  return panels
}

async function report(app = useApp.getState()) {
  const { sessionId, stored } = useWorkbench.getState()
  if (!sessionId || !stored) return
  const visit = opening
  const panels = localPanels(app)
  // Only send changed panels. Another browser may have changed the rest.
  for (const key of Object.keys(panels)) {
    if (!needsReport({ [key]: panels[key] }, stored)) delete panels[key]
  }
  if (!Object.keys(panels).length) return
  try {
    const state = await api.putWorkbench(sessionId, CLIENT_ID, panels, stored.revision)
    if (visit !== opening) return
    if (state.conflict) receiveState(sessionId, state, 'fetch')
    else receiveState(sessionId, state, CLIENT_ID)
    if (state.conflict) scheduleReport()
  } catch (err) {
    if (visit !== opening) return
    if (!err.status || err.status >= 500) scheduleReport(4000)
    else if (err.status !== 404) app.toast({ title: 'Could not save the workbench', description: err.message, tone: 'error' })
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
    if (!sameSession(sessionId) || controller !== useViewerScene.getState().controller) return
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
  const layouts = new Map()
  const layoutKey = (state) => `cryopilot-tabs:${state.projectId}:${sessionOf(state) || 'home'}`
  const restore = (state) => {
    const key = layoutKey(state)
    const layout = savedLayout(readJSON(key))
    openSession(sessionOf(state), layouts.get(key) || (layout && { layout }))
  }
  const current = useApp.getState()
  if (sessionOf(current) !== useWorkbench.getState().sessionId || current.projectId) restore(current)
  const unsubscribers = [
    useApp.subscribe((state, previous) => {
      const id = sessionOf(state)
      const prior = sessionOf(previous)
      const projectChanged = state.projectId !== previous.projectId
      if (id !== prior || projectChanged) {
        const { workbenchTabs, workbenchTab, workbenchOpen, closedTabs } = previous
        const { sequence, msa, stored } = useWorkbench.getState()
        if (prior) report(previous)
        layouts.set(layoutKey(previous), {
          layout: { workbenchTabs, workbenchTab, workbenchOpen }, closedTabs,
          reveal: lastReveal, revision: stored?.revision, sequence, msa,
        })
        restore(state)
      } else if (state.workbenchTabs !== previous.workbenchTabs || state.workbenchTab !== previous.workbenchTab || state.workbenchOpen !== previous.workbenchOpen) {
        const { workbenchTabs, workbenchTab, workbenchOpen } = state
        if (state.projectId) writeJSON(layoutKey(state), { workbenchTabs, workbenchTab, workbenchOpen })
        if (state.workbenchTab !== previous.workbenchTab) scheduleReport()
      }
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
    clearTimeout(reportTimer)
    clearTimeout(retryTimer)
    unsubscribers.forEach((unsubscribe) => unsubscribe())
  }
}
