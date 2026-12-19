import test from 'node:test'
import assert from 'node:assert/strict'
import { comparable, layerRequest, needsReport, storableUrl, storedLayer, storedSigma, viewerPlan } from './state.js'

const MODEL = { key: 'file:modeling:model.cif', kind: 'structure', url: '/api/projects/p/files/raw?root=modeling&path=model.cif', label: 'model.cif', visible: true, colorMode: 'chain' }
const MAP = { key: 'file:modeling:map.mrc', kind: 'volume', url: '/api/projects/p/files/raw?root=modeling&path=map.mrc&preview=1', label: 'map.mrc', visible: true, level: 0.02 }

test('only server and https URLs are stored', () => {
  assert.equal(storableUrl('/api/projects/p/files/raw'), true)
  assert.equal(storableUrl('https://files.rcsb.org/1abc.cif'), true)
  assert.equal(storableUrl('blob:http://localhost/1'), false)
  assert.equal(storedLayer({ ...MODEL, url: 'blob:x' }), null)
  assert.deepEqual(storedLayer({ ...MODEL, status: 'ready', requestColor: 'daq', daqDomain: [-1, 1] }, 'agent'), {
    key: MODEL.key, kind: 'structure', url: MODEL.url, label: 'model.cif', visible: true, source: 'agent', status: 'ready', colorMode: 'chain', color: 'daq', daqDomain: [-1, 1],
  })
})

test('a stored map loads at its contour level', () => {
  assert.deepEqual(layerRequest(MAP), { kind: 'volume', key: MAP.key, url: MAP.url, label: 'map.mrc', level: 0.02 })
})

test('the plan loads missing layers, removes stale ones and keeps dropped files', () => {
  const scene = [
    { key: 'old', kind: 'structure', url: '/api/projects/p/files/raw?path=old.cif', status: 'ready' },
    { key: 'dropped', kind: 'structure', url: 'blob:abc', status: 'ready' },
  ]
  const plan = viewerPlan({ layers: [MODEL, MAP] }, scene)
  assert.deepEqual(plan.requests.map((request) => [request.kind, request.key]), [
    ['remove', 'old'],
    ['structure', MODEL.key],
    ['volume', MAP.key],
  ])
  assert.deepEqual(plan.loads, [MODEL.key, MAP.key])
})

test('loads already asked for are not asked again', () => {
  const plan = viewerPlan({ layers: [MODEL] }, [], new Map([[MODEL.key, MODEL.url]]))
  assert.deepEqual(plan.requests, [])
})

test('a loaded layer gets visibility, colour and contour tweaks', () => {
  const shown = { ...MODEL, status: 'ready', visible: true, colorMode: 'uniform', colorModes: ['chain', 'uniform'] }
  const plan = viewerPlan({ layers: [{ ...MODEL, visible: false }] }, [shown])
  assert.deepEqual(plan.requests, [
    { kind: 'visible', key: MODEL.key, visible: false },
    { kind: 'color', key: MODEL.key, mode: 'chain' },
  ])
  const volume = viewerPlan({ layers: [{ ...MAP, sigma: 2 }] }, [{ ...MAP, status: 'ready', sigma: 1.5 }])
  assert.deepEqual(volume.requests, [{ kind: 'level', key: MAP.key, sigma: 2 }])
})

test('a level the agent gives changes a map that is already shown', () => {
  // The user set 3σ by hand; the agent then asks for an absolute level (mean + 3.5 sd) or for 3.5σ.
  const shown = { ...MAP, status: 'ready', sigma: 3, stats: { min: -0.2, max: 0.97, mean: 0.0274, sigma: 0.0946 } }
  const absolute = viewerPlan({ layers: [{ ...MAP, level: 0.0274 + 3.5 * 0.0946 }] }, [shown])
  assert.deepEqual(absolute.requests, [{ kind: 'level', key: MAP.key, sigma: 3.5 }])
  const relative = viewerPlan({ layers: [{ ...MAP, level: undefined, sigma: 3.5 }] }, [shown])
  assert.deepEqual(relative.requests, [{ kind: 'level', key: MAP.key, sigma: 3.5 }])
  // Once the viewer shows that level, nothing more is asked.
  assert.deepEqual(viewerPlan({ layers: [{ ...MAP, level: 0.0274 + 3.5 * 0.0946 }] }, [{ ...shown, sigma: 3.5 }]).requests, [])
  assert.equal(storedSigma({ ...MAP }, { stats: null }), null)
})

test('a level the user sets is what the browser reports', () => {
  const stored = { revision: 4, viewer: { layers: [{ ...MAP, level: undefined, sigma: 1.61, status: 'ready', source: 'agent' }], focus: null, selection: { count: 0, residues: [] } } }
  const layer = storedLayer({ ...MAP, status: 'ready', sigma: 3, opacity: 0.5, style: 'surface' }, 'agent')
  assert.equal(layer.sigma, 3)
  const panels = { viewer: { layers: [layer], focus: null, selection: { count: 0, residues: [] } } }
  assert.equal(needsReport(panels, stored), true)
})

test('a focus request is carried out once', () => {
  const target = { layers: [], focus_request: { id: 'f1', key: MODEL.key, chain: 'A', start: 40, end: 60 } }
  const first = viewerPlan(target, [])
  assert.equal(first.focus, 'f1')
  assert.deepEqual(first.requests.at(-1), { kind: 'focus', key: MODEL.key, chain: 'A', start: 40, end: 60 })
  assert.equal(viewerPlan(target, [], new Map(), 'f1').focus, null)
})

test('a report is needed only when the panels differ from the stored state', () => {
  const stored = { revision: 3, viewer: { layers: [MODEL] }, sequence: { root: 'modeling', path: 'a.fasta', cursor: null }, tab: 'viewer' }
  const same = { viewer: { layers: [MODEL], focus: null, selection: { count: 0, residues: [] } }, sequence: { root: 'modeling', path: 'a.fasta', cursor: null }, tab: 'viewer' }
  assert.equal(needsReport(same, stored), false)
  assert.equal(needsReport({ ...same, tab: 'msa' }, stored), true)
  assert.equal(needsReport({ ...same, sequence: { root: 'modeling', path: 'a.fasta', cursor: { record: 0, index: 4 } } }, stored), true)
  // A load that finished here is reported even when nothing else changed.
  assert.equal(needsReport({ ...same, viewer: { ...same.viewer, layers: [{ ...MODEL, status: 'ready' }] } }, stored), true)
  // Panels this browser does not report are not compared.
  assert.equal(needsReport({ tab: 'viewer' }, stored), false)
})

test('comparable ignores what browsers disagree on', () => {
  const a = comparable({ viewer: { layers: [{ ...MAP, sigma: 1.2345, label: 'x' }], focus: { chain: 'A', resnum: 5, resname: 'ALA', key: 'k' } } })
  const b = comparable({ viewer: { layers: [{ ...MAP, sigma: 1.2349, label: 'y' }], focus: { chain: 'A', resnum: 5 } } })
  assert.deepEqual(a, b)
})
