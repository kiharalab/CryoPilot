// Run with `npm test` (node --test). No browser and no dependency.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { anchorShift, edgePath, filterGraph, layoutGraph, lineage, rankMatches } from './layout.js'

const sample = JSON.parse(readFileSync(new URL('../../../dev/workflow-sample.json', import.meta.url), 'utf8'))

const job = (id, extra = {}) => ({ id, system: 'cryosparc', label: id, type: 'job', status: 'completed', outside: false, ...extra })
const code = (id, extra = {}) => ({ id, system: 'code', label: 'Code', type: 'code', status: 'completed', outside: false, ...extra })
const edge = (source, target, kind = 'data') => ({ id: `${source}>${target}:${kind}`, source, target, kind, label: null })

function assertNoOverlap(result) {
  const boxes = result.nodes
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i]
      const b = boxes[j]
      const apart = a.x + a.width <= b.x + 0.01 || b.x + b.width <= a.x + 0.01 || a.y + a.height <= b.y + 0.01 || b.y + b.height <= a.y + 0.01
      assert.ok(apart, `${a.id} overlaps ${b.id}`)
    }
  }
}

function assertParentsAbove(result, edges) {
  const byId = new Map(result.nodes.map((node) => [node.id, node]))
  for (const e of edges) {
    if (e.kind !== 'data') continue
    const s = byId.get(e.source)
    const t = byId.get(e.target)
    assert.ok(s.y + s.height <= t.y, `${e.source} is not above ${e.target}`)
  }
}

/** A session-like graph: a long chain with failed siblings, side branches, code steps, and loose jobs. */
function synthetic(count, edgeTarget) {
  const nodes = []
  const edges = []
  let seed = 7
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648
    return seed / 2147483648
  }
  for (let i = 0; i < count; i++) {
    const isCode = i % 8 === 7
    nodes.push(isCode ? code(`n${i}`) : job(`n${i}`, { status: random() < 0.2 ? 'failed' : 'completed' }))
    if (i === 0) continue
    if (isCode) edges.push(edge(`n${Math.max(0, i - 1 - Math.floor(random() * 6))}`, `n${i}`, random() < 0.5 ? 'reference' : 'after'))
    else edges.push(edge(`n${Math.max(0, i - 1 - Math.floor(random() * 3))}`, `n${i}`))
  }
  while (edges.length < edgeTarget) {
    const a = Math.floor(random() * count)
    const b = Math.floor(random() * count)
    if (a < b && !nodes[a].id.startsWith('c') && nodes[b].system !== 'code') edges.push(edge(`n${a}`, `n${b}`))
  }
  return { nodes, edges }
}

test('the sample lays out without overlaps, parents above children, and a bounded aspect', () => {
  const result = layoutGraph(sample.nodes, sample.edges)
  assert.equal(result.nodes.length, sample.nodes.length)
  assert.equal(result.edges.length, sample.edges.length)
  assertNoOverlap(result)
  assertParentsAbove(result, sample.edges)
  // The sample is mostly one chain, so a tall picture is right; it must not be a single column.
  const aspect = result.height / result.width
  assert.ok(aspect < 6 && aspect > 0.25, `aspect ${aspect.toFixed(2)}`)
  assert.ok(result.width >= 2 * 184, `width ${Math.round(result.width)}`)
})

test('the layout is deterministic', () => {
  const first = layoutGraph(sample.nodes, sample.edges)
  const second = layoutGraph(structuredClone(sample.nodes), structuredClone(sample.edges))
  assert.deepEqual(first, second)
})

test('every route runs from its source card to its target card', () => {
  const result = layoutGraph(sample.nodes, sample.edges)
  const byId = new Map(result.nodes.map((node) => [node.id, node]))
  const routes = new Map(result.edges.map((route) => [route.id, route.points]))
  for (const e of sample.edges) {
    const points = routes.get(e.id)
    const s = byId.get(e.source)
    const t = byId.get(e.target)
    const [x0, y0] = points[0]
    const [x1, y1] = points[points.length - 1]
    assert.ok(x0 >= s.x && x0 <= s.x + s.width && (Math.abs(y0 - s.y) < 0.01 || Math.abs(y0 - s.y - s.height) < 0.01), `${e.id} start`)
    assert.ok(x1 >= t.x && x1 <= t.x + t.width && (Math.abs(y1 - t.y) < 0.01 || Math.abs(y1 - t.y - t.height) < 0.01), `${e.id} end`)
    assert.match(edgePath(points), /^M[\d.-]+,[\d.-]+( [LC][\d., -]+)+$/)
  }
})

test('a code step sits one layer under its job, and a job it created sits under the code step', () => {
  const result = layoutGraph(sample.nodes, sample.edges)
  const layer = new Map(result.nodes.map((node) => [node.id, node.layer]))
  assert.equal(layer.get('code:310'), layer.get('cs:J6') + 1)
  assert.equal(layer.get('code:700'), layer.get('cs:J17') + 1)
  assert.equal(layer.get('cs:J20'), layer.get('code:700') + 1)
  // An "after" link does not pull its job down.
  assert.equal(layer.get('cs:J10'), layer.get('cs:J9') + 1)
})

test('a parent outside the workspace sits just above its child', () => {
  const result = layoutGraph(sample.nodes, sample.edges)
  const layer = new Map(result.nodes.map((node) => [node.id, node.layer]))
  assert.equal(layer.get('cs:J90'), layer.get('cs:J17') - 1)
})

test('each node has one primary parent, and the other edges are direct secondary curves', () => {
  const nodes = [job('a'), job('b'), job('c'), job('d'), job('e')]
  const edges = [edge('a', 'b'), edge('b', 'c'), edge('c', 'd'), edge('d', 'e'), edge('a', 'e')]
  const result = layoutGraph(nodes, edges)
  const long = result.edges.find((r) => r.id === 'a>e:data')
  assert.equal(long.secondary, true, 'the skip edge is secondary because d is deeper than a')
  assert.equal(long.points.length, 2)
  const target = new Map(edges.map((e) => [e.id, e.target]))
  const primary = result.edges.filter((r) => !r.secondary)
  assert.deepEqual(primary.map((r) => target.get(r.id)).sort(), ['b', 'c', 'd', 'e'])

  const all = layoutGraph(sample.nodes, sample.edges)
  const primaryIn = new Map()
  const sampleTarget = new Map(sample.edges.map((e) => [e.id, e.target]))
  for (const route of all.edges) {
    if (route.secondary) continue
    const id = sampleTarget.get(route.id)
    primaryIn.set(id, (primaryIn.get(id) || 0) + 1)
  }
  for (const [id, count] of primaryIn) assert.equal(count, 1, `${id} has ${count} primary parents`)
  for (const route of all.edges.filter((r) => r.secondary)) assert.equal(route.points.length, 2, `${route.id} is direct`)
})

test('a long chain with failed siblings and skip edges stays straight', () => {
  const nodes = []
  const edges = []
  for (let i = 0; i < 60; i++) {
    nodes.push(job(`s${i}`))
    if (i > 0) edges.push(edge(`s${i - 1}`, `s${i}`))
    for (let k = 0; k < (i * 7) % 3; k++) {
      nodes.push(job(`f${i}_${k}`, { status: 'failed' }))
      edges.push(edge(`s${Math.max(0, i - 1)}`, `f${i}_${k}`))
    }
    if (i > 3 && i % 6 === 0) edges.push(edge(`s${i - 3}`, `s${i}`))
  }
  const result = layoutGraph(nodes, edges)
  assertNoOverlap(result)
  const spine = result.nodes.filter((node) => node.id.startsWith('s')).map((node) => node.x)
  const range = Math.max(...spine) - Math.min(...spine)
  assert.ok(range <= 120, `spine x range ${Math.round(range)}`)
  assert.ok(result.width < 1200, `width ${Math.round(result.width)}`)
  const byId = new Map(result.nodes.map((node) => [node.id, node]))
  assert.equal(Math.round(byId.get('s59').x), Math.round(byId.get('s58').x), 'the newest job sits under its parent')
})

test('a cycle does not hang and still gives a layout', () => {
  const nodes = [job('a'), job('b'), job('c'), job('d')]
  const edges = [edge('a', 'b'), edge('b', 'c'), edge('c', 'a'), edge('c', 'd'), edge('d', 'd'), edge('d', 'b', 'reference')]
  const result = layoutGraph(nodes, edges)
  assert.equal(result.nodes.length, 4)
  assertNoOverlap(result)
  for (const route of result.edges) assert.ok(route.points.length >= 2)
})

test('loose nodes and small components go in a block beside the main graph', () => {
  const nodes = [job('a'), job('b'), job('c'), job('d'), job('e')]
  const edges = [edge('a', 'b'), edge('b', 'c'), edge('c', 'd'), edge('c', 'e')]
  for (let i = 0; i < 40; i++) nodes.push(job(`loose${i}`))
  nodes.push(job('pair1'), job('pair2'))
  edges.push(edge('pair1', 'pair2'))
  const result = layoutGraph(nodes, edges)
  assertNoOverlap(result)
  const main = result.nodes.filter((node) => 'abcde'.includes(node.id) && node.id.length === 1)
  const mainRight = Math.max(...main.map((node) => node.x + node.width))
  const loose = result.nodes.filter((node) => node.id.startsWith('loose'))
  assert.ok(loose.every((node) => node.x > mainRight), 'loose nodes sit right of the main graph')
  const rows = new Set(loose.map((node) => node.y)).size
  assert.ok(rows > 2, `wrapped into ${rows} rows, not one endless row`)
  assert.ok(result.width / result.height < 4, `aspect ${(result.width / result.height).toFixed(2)}`)
})

test('a graph with only loose nodes wraps into a block', () => {
  const nodes = Array.from({ length: 30 }, (_, i) => job(`x${i}`))
  const result = layoutGraph(nodes, [])
  assertNoOverlap(result)
  assert.ok(result.width / result.height < 4 && result.height / result.width < 4)
})

test('250 nodes and 400 edges lay out well under 100 ms', () => {
  const { nodes, edges } = synthetic(250, 400)
  layoutGraph(nodes, edges) // warm up the JIT
  const runs = []
  for (let i = 0; i < 5; i++) {
    const start = performance.now()
    const result = layoutGraph(nodes, edges)
    runs.push(performance.now() - start)
    if (i === 0) {
      assertNoOverlap(result)
      assertParentsAbove(result, edges)
    }
  }
  runs.sort((a, b) => a - b)
  assert.ok(runs[2] < 100, `median ${runs[2].toFixed(1)} ms`)
})

/**
 * The shape of a long real session: a 30-layer trunk, three wide fan-outs of mostly leaf jobs,
 * 60 long data edges, 30 code steps that each read 1 to 4 jobs, and a parentless tree that joins
 * the trunk part way down.
 */
function sessionShape() {
  const nodes = []
  const edges = []
  const seen = new Set()
  const add = (source, target, kind = 'data') => {
    const key = `${source}>${target}`
    if (source === target || seen.has(key)) return false
    seen.add(key)
    edges.push(edge(source, target, kind))
    return true
  }
  let seed = 11
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648
    return seed / 2147483648
  }
  const pick = (list) => list[Math.floor(random() * list.length)]
  const jobs = []
  for (let i = 0; i < 30; i++) {
    nodes.push(job(`t${i}`))
    jobs.push({ id: `t${i}`, depth: i })
    if (i) add(`t${i - 1}`, `t${i}`)
  }
  for (const [at, count] of [[5, 23], [14, 11], [22, 6]]) {
    for (let k = 0; k < count; k++) {
      const id = `f${at}_${k}`
      nodes.push(job(id, { status: random() < 0.3 ? 'failed' : 'completed' }))
      add(`t${at}`, id)
      jobs.push({ id, depth: at + 1 })
      // A few fan children grow a short branch of their own.
      if (k % 8 === 3) {
        nodes.push(job(`${id}_x`))
        add(id, `${id}_x`)
        jobs.push({ id: `${id}_x`, depth: at + 2 })
      }
    }
  }
  nodes.push(job('r0'), job('r1'), job('r2'))
  add('r0', 'r1')
  add('r1', 'r2')
  add('r2', 't16')
  let long = 0
  while (long < 60) {
    const a = pick(jobs)
    const b = pick(jobs)
    if (b.depth > a.depth + 1 && add(a.id, b.id)) long++
  }
  for (let c = 0; c < 30; c++) {
    const id = `c${c}`
    nodes.push(code(id))
    const refs = 1 + Math.floor(random() * 4)
    for (let r = 0; r < refs; r++) add(pick(jobs).id, id, 'reference')
  }
  return { nodes, edges }
}

test('a session-shaped graph fits the size budget, stays clean, and is fast', () => {
  const { nodes, edges } = sessionShape()
  assert.equal(nodes.filter((node) => node.system === 'code').length, 30)
  const result = layoutGraph(nodes, edges)
  assert.ok(result.width <= 4500, `width ${Math.round(result.width)}`)
  assert.ok(result.height <= 9000, `height ${Math.round(result.height)}`)
  assertNoOverlap(result)
  assertParentsAbove(result, edges)
  assert.deepEqual(layoutGraph(structuredClone(nodes), structuredClone(edges)), result)
  const runs = []
  for (let i = 0; i < 5; i++) {
    const start = performance.now()
    layoutGraph(nodes, edges)
    runs.push(performance.now() - start)
  }
  runs.sort((a, b) => a - b)
  assert.ok(runs[2] < 100, `median ${runs[2].toFixed(1)} ms`)
})

test('search matches rank an exact label, then a prefix, then reading order', () => {
  const nodes = new Map(['J1', 'J12', 'J21', 'J120'].map((id) => [id, { id, label: id }]))
  const boxes = new Map([
    ['J1', { x: 0, y: 300 }],
    ['J12', { x: 200, y: 100 }],
    ['J21', { x: 0, y: 0 }],
    ['J120', { x: 0, y: 100 }],
  ])
  assert.deepEqual(rankMatches(['J120', 'J12'], 'j12', nodes, boxes), ['J12', 'J120'])
  assert.deepEqual(rankMatches(['J21', 'J12', 'J120', 'J1'], 'J1', nodes, boxes), ['J1', 'J120', 'J12', 'J21'])
})

test('anchorShift keeps the selected card, else the card nearest the centre, still across a refresh', () => {
  const withIds = (result) => ({ ...result, byId: new Map(result.nodes.map((box) => [box.id, box])) })
  const { nodes, edges } = sessionShape()
  const before = withIds(layoutGraph(nodes, edges))
  const grown = [...nodes, job('new1'), job('new2')]
  const after = withIds(layoutGraph(grown, [...edges, edge('t29', 'new1'), edge('r0', 'new2')]))

  const selected = anchorShift(before, after, [0, 0], 't20')
  assert.equal(selected.id, 't20')
  assert.equal(selected.dx, after.byId.get('t20').x - before.byId.get('t20').x)
  assert.equal(selected.dy, after.byId.get('t20').y - before.byId.get('t20').y)

  const box = before.byId.get('f5_3')
  const nearest = anchorShift(before, after, [box.x + box.width / 2 + 5, box.y + box.height / 2], 'gone')
  assert.equal(nearest.id, 'f5_3', 'a selection missing from the new layout falls back to the nearest card')

  const same = anchorShift(before, withIds(layoutGraph(nodes, edges)), [0, 0])
  assert.deepEqual([same.dx, same.dy], [0, 0])
  assert.equal(anchorShift(before, withIds(layoutGraph([job('zz')], [])), [0, 0]), null, 'no shared card, no shift')
})

test('lineage follows data and reference edges, and only one hop across an "after" edge', () => {
  const { up, down } = lineage('cs:J17', sample.edges)
  for (const id of ['cs:J16', 'cs:J15', 'cs:J1', 'cs:J90']) assert.ok(up.has(id), `up has ${id}`)
  for (const id of ['cs:J21', 'cs:J22', 'code:700', 'cs:J20', 'relion:Refine3D/job002', 'cs:J19']) assert.ok(down.has(id), `down has ${id}`)
  assert.ok(!up.has('cs:J18') && !down.has('cs:J18'), 'a sibling is not in the lineage')
  assert.ok(!down.has('code:905'), 'a code step placed after an ancestor is not downstream')

  const afterStep = lineage('code:520', sample.edges)
  assert.deepEqual([...afterStep.up], ['cs:J9'])
  assert.equal(afterStep.down.size, 0)

  const fromJob = lineage('cs:J9', sample.edges)
  assert.ok(fromJob.down.has('code:520'))
  assert.equal(lineage(null, sample.edges).up.size, 0)
})

test('filterGraph hides systems and failed jobs and bridges across them', () => {
  const nodes = [job('a'), job('b', { status: 'failed' }), job('c'), code('k'), job('x')]
  const edges = [edge('a', 'b'), edge('b', 'c'), edge('a', 'k', 'reference'), edge('k', 'x', 'reference')]
  const hidden = filterGraph(nodes, edges, { hideFailed: true })
  assert.deepEqual(
    hidden.nodes.map((node) => node.id),
    ['a', 'c', 'k', 'x'],
  )
  const bridge = hidden.edges.find((e) => e.bridged)
  assert.deepEqual({ source: bridge.source, target: bridge.target, kind: bridge.kind }, { source: 'a', target: 'c', kind: 'data' })

  const noCode = filterGraph(nodes, edges, { systems: { code: false } })
  assert.ok(!noCode.nodes.some((node) => node.system === 'code'))
  const codeBridge = noCode.edges.find((e) => e.bridged)
  assert.deepEqual({ source: codeBridge.source, target: codeBridge.target, kind: codeBridge.kind }, { source: 'a', target: 'x', kind: 'reference' })
})

test('a bridge takes the weakest kind on its path and never repeats a direct edge', () => {
  const nodes = [job('a'), job('h1', { status: 'killed' }), job('h2', { status: 'failed' }), job('d')]
  const edges = [edge('a', 'h1'), edge('h1', 'h2', 'after'), edge('h2', 'd'), edge('a', 'd', 'reference')]
  const result = filterGraph(nodes, edges, { hideFailed: true })
  assert.equal(result.edges.filter((e) => e.bridged).length, 0, 'a and d already have a direct edge')

  const without = filterGraph(nodes, edges.slice(0, 3), { hideFailed: true })
  const bridges = without.edges.filter((e) => e.bridged)
  assert.equal(bridges.length, 1)
  assert.equal(bridges[0].kind, 'after')
  assert.equal(bridges[0].id, 'bridge:a>d')
})

test('filterGraph keeps every node for a query and lists the matches', () => {
  const result = filterGraph(sample.nodes, sample.edges, { query: 'refine' })
  assert.equal(result.nodes.length, sample.nodes.length)
  assert.ok(result.matches.includes('cs:J17'))
  assert.ok(result.matches.includes('relion:Refine3D/job002'))
  assert.ok(!result.matches.includes('cs:J1'))
  assert.deepEqual(filterGraph(sample.nodes, sample.edges, { query: '  ' }).matches, [])
  assert.deepEqual(filterGraph(sample.nodes, sample.edges, { query: 'j21' }).matches, ['cs:J21'])
})

test('the sample keeps a connected picture with code and failed jobs hidden', () => {
  const filtered = filterGraph(sample.nodes, sample.edges, { systems: { code: false }, hideFailed: true })
  const result = layoutGraph(filtered.nodes, filtered.edges)
  assertNoOverlap(result)
  const ids = new Set(filtered.edges.flatMap((e) => [e.source, e.target]))
  assert.ok(ids.has('cs:J20'), 'the job a code step created stays linked')
})
