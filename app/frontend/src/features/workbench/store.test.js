import test from 'node:test'
import assert from 'node:assert/strict'
import { currentResult, useDaq } from '../daq/store.js'
import { useViewerScene } from '../viewer/scene.js'
import { api } from '../../lib/api.js'

// Exercise store transitions without rendering or a live server.
globalThis.document = { documentElement: { dataset: {} } }
globalThis.window = { setTimeout: () => 0 }
const { useApp } = await import('../../store/app.js')
const { openSequence, receiveState, startWorkbenchSync, useWorkbench } = await import('./store.js')
const app = useApp.getState
const tabs = () => app().workbenchTabs.map(({ value }) => value)

function setup(t) {
  useApp.setState(useApp.getInitialState(), true)
  useWorkbench.setState(useWorkbench.getInitialState(), true)
  const pending = []
  t.mock.method(api, 'putWorkbench', async () => ({ revision: 1 }))
  t.mock.method(api, 'workbench', () => new Promise((resolve) => pending.push(resolve)))
  t.after(startWorkbenchSync())
  return async (state) => {
    pending.shift()(state)
    await Promise.resolve()
  }
}

test('a late restore cannot replace a newer visit, an opened file, or a newer event', async (t) => {
  const respond = setup(t)
  app().openSession('a')
  app().openSession('b')
  app().openSession('a')
  await respond({ revision: 1, tab: 'maps', reveal: 1 })
  assert.equal(useWorkbench.getState().stored, null)
  await respond({ revision: 2, tab: 'workflow' })
  openSequence({ root: 'modeling', path: 'new.fasta' })
  receiveState('a', { revision: 4, tab: 'msa', reveal: 2 }, 'agent')
  await respond({ revision: 3, tab: 'files', reveal: 1 })
  assert.deepEqual(tabs(), ['viewer', 'sequence', 'msa'])
  assert.equal(app().workbenchTab, 'msa')
  assert.equal(useWorkbench.getState().stored.revision, 4)
})

test('a file opened while the initial workbench loads wins over its old tab and file', async (t) => {
  const respond = setup(t)
  app().openSession('a')
  openSequence({ root: 'modeling', path: 'new.fasta' })
  await respond({ revision: 1, tab: 'maps', reveal: 1, sequence: { path: 'old.fasta' } })
  assert.equal(app().workbenchTab, 'sequence')
  assert.equal(useWorkbench.getState().sequence.path, 'new.fasta')
})

test('session layouts remember closes and previews, and only new reveals reopen tools', async (t) => {
  const respond = setup(t)
  const stored = { revision: 1, tab: 'workflow', reveal: 1 }
  app().openSession('a')
  await respond(stored)
  assert.deepEqual(tabs(), ['workflow'])
  app().closeWorkbenchTab('workflow')
  app().openSession('b')
  await respond({ revision: 0 })
  app().openFile({ root: 'files', path: 'notes.md' })
  app().openSession('a')
  await respond(stored)
  assert.equal(app().workbenchOpen, false)
  assert.deepEqual(tabs(), [])
  receiveState('a', { ...stored, revision: 2 }, 'other-browser')
  assert.equal(app().workbenchOpen, false)
  receiveState('a', { ...stored, revision: 3, reveal: 2 }, 'agent')
  assert.deepEqual(tabs(), ['workflow'])
  assert.equal(app().workbenchOpen, true)
  app().openSession('b')
  await respond({ revision: 0 })
  assert.deepEqual(tabs(), ['viewer', 'file:files:notes.md'])
  assert.equal(app().workbenchTab, 'file:files:notes.md')
  useApp.setState({ projectId: 'other', view: { name: 'home' } })
  assert.deepEqual(tabs(), ['viewer'])
})

test('background scene changes stay quiet, explicit tools open even after the last tab closed', (t) => {
  setup(t)
  app().closeWorkbenchTab('viewer')
  app().showInViewer({ kind: 'structure' }, { reveal: false })
  app().showInViewer({ kind: 'remove' })
  assert.deepEqual(tabs(), [])
  assert.equal(app().workbenchOpen, false)
  app().openDaq('quality.csv')
  assert.equal(app().daqFocusPath, 'quality.csv')
  app().showInViewer({ kind: 'volume' })
  assert.deepEqual(tabs(), ['daq', 'viewer'])
  assert.equal(app().workbenchTab, 'viewer')
  assert.equal(app().takeViewerRequests().length, 3)
})

test('hidden sessions stay hidden and a quick switch retains a locally opened sequence', async (t) => {
  const respond = setup(t)
  const state = { revision: 3, tab: 'files', sequence: { root: 'files', path: 'old.fa' } }
  app().openSession('a')
  await respond(state)
  openSequence({ root: 'files', path: 'latest.fa' })
  app().openSession('b')
  await respond({ revision: 0 })
  app().toggleWorkbench(false)
  app().openSession('a')
  await respond(state)
  assert.equal(app().workbenchOpen, true)
  assert.equal(app().workbenchTab, 'sequence')
  assert.equal(useWorkbench.getState().sequence.path, 'latest.fa')
  app().openSession('b')
  await respond({ revision: 0 })
  assert.equal(app().workbenchOpen, false)
  assert.equal(useWorkbench.getState().sequence, null)
})

test('an old scene, selected residue, pending loads and DAQ do not enter another session', async (t) => {
  const respond = setup(t)
  useApp.setState({ projectId: 'A', project: { id: 'A' } })
  app().openSession('one')
  await respond({ revision: 0 })
  useViewerScene.setState({ controller: {}, layers: [{ key: 'layer' }], picked: { focus: { resnum: 47 } } })
  app().showInViewer({ kind: 'volume', key: 'queued' })
  useDaq.setState({ projectId: 'A', selected: 'previous.csv', results: [] })
  app().openSession('two')
  await respond({ revision: 0 })
  assert.deepEqual(useViewerScene.getState(), useViewerScene.getInitialState())
  assert.equal(useDaq.getState().selected, null)
  assert.deepEqual(app().viewerRequests, [])
  useViewerScene.setState({ controller: {}, layers: [{ key: 'layer2' }] })
  useApp.setState({ projectId: 'B', project: { id: 'B' }, view: { name: 'home' } })
  assert.equal(useViewerScene.getState().controller, null)
  assert.equal(api.putWorkbench.mock.calls.some(({ arguments: [id, , panels] }) => id === 'two' && panels.daq), false)
})

test('the displayed DAQ path is reported even when another model is coloured', async (t) => {
  const respond = setup(t)
  useApp.setState({ projectId: 'A', project: { id: 'A' } })
  app().openSession('one')
  await respond({ revision: 1 })
  const older = { path: 'old/daq_scores.csv' }
  const newer = { path: 'new/daq_scores.csv' }
  useDaq.setState({ projectId: 'A', results: [newer, older], selected: null, shown: { result: older } })
  app().setWorkbenchTab('daq')
  app().openSession('two') // flush the report before the debounce
  assert.deepEqual(api.putWorkbench.mock.calls[0].arguments[2].daq, { path: newer.path, shown: false, follow_latest: true, metric: 'aa_mean' })
  assert.equal(currentResult([newer], older.path), null)
})

test('turning off Follow agent signals a new tab without interrupting a preview', async (t) => {
  const respond = setup(t)
  app().openSession('one')
  await respond({ revision: 0 })
  app().setFollowAgent(false)
  app().openFile({ root: 'files', path: 'notes.md' })
  receiveState('one', { revision: 1, reveal: 1, tab: 'maps' }, 'agent')
  assert.equal(app().workbenchTab, 'file:files:notes.md')
  assert.equal(app().workbenchTabs.at(-1).unread, true)
  app().setWorkbenchTab('maps')
  assert.equal(app().workbenchTabs.at(-1).unread, false)
})

test('a fresh notification opens the owning project and sidebar polling reconciles deletions', async (t) => {
  useApp.setState(useApp.getInitialState(), true)
  const alert = { id: 'alert', project_id: 'B' }
  const active = { id: 'background', runtime: { running: true, state: 'running' } }
  t.mock.method(api, 'projects', async () => ({ projects: [{ id: 'A' }, { id: 'B' }] }))
  t.mock.method(api, 'session', async () => alert)
  t.mock.method(api, 'project', async (id) => ({ id, sessions: [alert, active, { id: 'gone' }] }))
  t.mock.method(api, 'projectSessions', async () => ({
    sessions: [{ id: 'background', runtime: { running: true, state: 'idle' } }],
  }))
  await app().loadProjects(alert.id)
  assert.equal(app().projectId, 'B')
  assert.equal(app().view.sessionId, 'alert')
  await app().refreshSessions()
  assert.deepEqual(app().project.sessions.map((s) => s.id), ['background'])
  assert.equal(app().view.name, 'home')
  assert.equal(app().sessionPrefs.background.unread, true)
  app().openSession('background')
  assert.equal(app().sessionPrefs.background.unread, false)
})
