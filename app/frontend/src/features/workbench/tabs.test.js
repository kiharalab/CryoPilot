import test from 'node:test'
import assert from 'node:assert/strict'
import { TABS } from './state.js'
import { closeTab, fileTabId, initialTabs, moveTab, openTab, pinTab, reopenTab, savedLayout, toggleTabs } from './tabs.js'

const start = () => ({ ...initialTabs(), workbenchOpen: true })
const values = (state) => state.workbenchTabs.map((tab) => tab.value)
const file = { root: 'modeling', path: 'data/notes.md', name: 'notes.md' }

test('start with one tool, append in open order, and reuse an existing tool in place', () => {
  let state = start()
  assert.deepEqual(values(state), ['viewer'])
  for (const value of TABS) state = openTab(state, value)
  const selected = openTab(state, 'workflow')
  assert.deepEqual(values(selected), TABS)
  assert.equal(selected.workbenchTab, 'workflow')
  assert.strictEqual(selected.workbenchTabs, state.workbenchTabs)
  assert.deepEqual(initialTabs('maps').workbenchTabs, [{ value: 'maps' }])
})

test('tools and previews share one order, and a file is identified by root and path', () => {
  const other = { ...file, root: 'files' }
  let state = openTab(start(), fileTabId(file), file)
  state = openTab(state, 'files')
  state = openTab(state, fileTabId(other), other)
  state = openTab(state, fileTabId(file), { ...file })
  assert.deepEqual(values(state), ['viewer', fileTabId(file), 'files', fileTabId(other)])
  assert.equal(state.workbenchTab, fileTabId(file))
  assert.deepEqual(state.workbenchTabs[1].file, file)
})

test('closing a background tab preserves focus, closing the selected tab prefers right then left', () => {
  let state = openTab(openTab(openTab(start(), 'maps'), 'files'), fileTabId(file), file)
  state = { ...state, ...closeTab(state, 'viewer') }
  assert.equal(state.workbenchTab, fileTabId(file))
  state = openTab(state, 'files')
  state = { ...state, ...closeTab(state, 'files') }
  assert.equal(state.workbenchTab, fileTabId(file))
  state = { ...state, ...closeTab(state, fileTabId(file)) }
  assert.equal(state.workbenchTab, 'maps')
  assert.deepEqual(values(state), ['maps'])
  assert.strictEqual(openTab(state, fileTabId(file)), state)
  assert.strictEqual(closeTab(state, 'missing'), state)
})

test('hide and show preserve the layout, closing the last tab collapses only the workbench', () => {
  const state = { ...openTab(start(), 'daq'), bottomOpen: true, daqFocusPath: 'results.csv' }
  const hidden = { ...state, ...toggleTabs(state) }
  assert.equal(hidden.workbenchOpen, false)
  assert.deepEqual({ ...hidden, ...toggleTabs(hidden) }, state)
  const closed = { ...hidden, ...closeTab(hidden, 'daq') }
  assert.equal(closed.workbenchOpen, false)
  assert.equal(closed.daqFocusPath, null)
  const last = { ...state, ...closeTab(state, 'viewer') }
  const empty = { ...last, ...closeTab(last, 'daq') }
  assert.equal(empty.workbenchOpen, false)
  assert.equal(empty.workbenchTab, null)
  assert.equal(empty.bottomOpen, true)
  assert.deepEqual(values(empty), [])
  assert.deepEqual(values(toggleTabs(empty, true)), ['viewer'])
  assert.deepEqual(values(openTab(empty, 'sequence')), ['sequence'])
})

test('pinning protects a tab, dragging stays inside its group and reopening keeps the file', () => {
  const id = fileTabId(file)
  let state = openTab(openTab(start(), 'files'), id, file)
  state = { ...state, ...pinTab(state, id) }
  assert.deepEqual(values(state), [id, 'viewer', 'files'])
  assert.strictEqual(closeTab(state, id), state)
  assert.strictEqual(moveTab(state, id, 'viewer'), state)
  state = { ...state, ...moveTab(state, 'viewer', 'files'), workbenchOpen: false }
  assert.deepEqual(values(state), [id, 'files', 'viewer'])
  state = { ...state, ...pinTab(state, id) }
  state = { ...state, ...closeTab(state, id) }
  state = { ...state, ...reopenTab(state) }
  assert.equal(state.workbenchTab, id)
  assert.equal(state.workbenchOpen, true)
  assert.deepEqual(state.workbenchTabs.at(-1).file, file)
  assert.deepEqual(savedLayout(JSON.parse(JSON.stringify(state))).workbenchTabs, state.workbenchTabs)
  assert.equal(savedLayout({ workbenchTabs: [{ value: 'bad' }] }), null)
})
