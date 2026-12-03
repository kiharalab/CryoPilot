// Layered top-to-bottom layout for the workflow graph, and the pure helpers the
// panel needs (lineage, filtering, search order, edge paths). No React and no
// DOM, so it runs under `node --test`.
//
// Steps per connected component: break cycles, assign layers by longest path
// over data edges, pick one primary parent per node, and lay the resulting
// forest out as a tidy tree whose leaf children form grid blocks. Every other
// link is a secondary edge: one direct curve that takes no space. Components
// with a few nodes are packed in a block beside the main graph.

export const SIZES = {
  job: { width: 184, height: 64 },
  code: { width: 148, height: 44 },
  outside: { width: 104, height: 32 },
}

const DEFAULTS = {
  gapX: 24,
  gapY: 64,
  rowGap: 12,
  cellGap: 12,
  leafColumns: 4,
  leafAspect: 3,
  corridor: 24,
  componentGap: 96,
  smallComponent: 3,
}

const STRENGTH = { after: 0, reference: 1, data: 2 }
const KIND_BY_STRENGTH = ['after', 'reference', 'data']

export function nodeKind(node) {
  if (node.outside) return 'outside'
  if (node.system === 'code') return 'code'
  return 'job'
}

/**
 * nodes: [{id, system, outside, …}], edges: [{id, source, target, kind}]
 * Returns {nodes: [{id, x, y, width, height, layer}], edges: [{id, points, secondary}], width, height, rootId}.
 * x and y are the top-left corner of a card; points run from source to target. rootId is the first
 * root of the main graph, where the first view opens.
 */
export function layoutGraph(nodes, edges, options = {}) {
  const opts = { ...DEFAULTS, ...options, sizes: { ...SIZES, ...(options.sizes || {}) } }
  const index = new Map()
  nodes.forEach((node, i) => {
    if (!index.has(node.id)) index.set(node.id, i)
  })
  const valid = edges.filter((edge) => index.has(edge.source) && index.has(edge.target) && edge.source !== edge.target)

  // Connected components, ignoring direction.
  const parent = nodes.map((_, i) => i)
  const find = (i) => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]]
      i = parent[i]
    }
    return i
  }
  for (const edge of valid) {
    const a = find(index.get(edge.source))
    const b = find(index.get(edge.target))
    if (a !== b) parent[Math.max(a, b)] = Math.min(a, b)
  }
  const groups = new Map()
  nodes.forEach((node, i) => {
    if (index.get(node.id) !== i) return
    const root = find(i)
    if (!groups.has(root)) groups.set(root, { nodes: [], edges: [] })
    groups.get(root).nodes.push(i)
  })
  for (const edge of valid) groups.get(find(index.get(edge.source))).edges.push(edge)

  const components = [...groups.values()].map((group) => layoutComponent(group, nodes, index, opts))
  return pack(components, opts)
}

function layoutComponent(group, allNodes, index, opts) {
  const n = group.nodes.length
  const local = new Map(group.nodes.map((global, i) => [global, i]))
  const real = group.nodes.map((global) => {
    const node = allNodes[global]
    const size = opts.sizes[nodeKind(node)]
    return { id: node.id, width: size.width, height: size.height }
  })
  const links = group.edges.map((edge) => ({
    edge,
    s: local.get(index.get(edge.source)),
    t: local.get(index.get(edge.target)),
    strength: STRENGTH[edge.kind] ?? 0,
  }))

  // 1. Break cycles: a depth-first search reverses every edge that points back to a node on the stack.
  const out = Array.from({ length: n }, () => [])
  links.forEach((link, i) => out[link.s].push(i))
  const state = new Uint8Array(n) // 0 new, 1 on stack, 2 done
  for (let start = 0; start < n; start++) {
    if (state[start]) continue
    const stack = [[start, 0]]
    state[start] = 1
    while (stack.length) {
      const top = stack[stack.length - 1]
      const [v, k] = top
      if (k >= out[v].length) {
        state[v] = 2
        stack.pop()
        continue
      }
      top[1] += 1
      const link = links[out[v][k]]
      if (state[link.t] === 1) link.reversed = true
      else if (state[link.t] === 0) {
        state[link.t] = 1
        stack.push([link.t, 0])
      }
    }
  }
  for (const link of links) {
    link.u = link.reversed ? link.t : link.s
    link.v = link.reversed ? link.s : link.t
  }

  // 2. Layers. A node with data parents sits under its deepest data parent; a node with only
  // reference or "after" parents (a code step, or a job a code step created) sits under the deepest of those.
  const inLinks = Array.from({ length: n }, () => [])
  const outLinks = Array.from({ length: n }, () => [])
  for (const link of links) {
    inLinks[link.v].push(link)
    outLinks[link.u].push(link)
  }
  const indegree = inLinks.map((list) => list.length)
  const order = []
  const queue = []
  for (let i = 0; i < n; i++) if (!indegree[i]) queue.push(i)
  for (let head = 0; head < queue.length; head++) {
    const v = queue[head]
    order.push(v)
    for (const link of outLinks[v]) if (--indegree[link.v] === 0) queue.push(link.v)
  }
  const layer = new Array(n).fill(0)
  for (const v of order) {
    const incoming = inLinks[v]
    if (!incoming.length) continue
    const data = incoming.filter((link) => link.edge.kind === 'data')
    const from = data.length ? data : incoming
    layer[v] = Math.max(...from.map((link) => layer[link.u] + 1))
  }
  // Nodes without parents (outside stubs, lone imports) sit just above their highest child.
  for (const v of order) {
    if (inLinks[v].length || !outLinks[v].length) continue
    const below = Math.min(...outLinks[v].map((link) => layer[link.v]))
    if (below - 1 > layer[v]) layer[v] = below - 1
  }
  const minLayer = Math.min(...layer)
  for (let i = 0; i < n; i++) layer[i] -= minLayer

  // 3. Primary tree: each node hangs from one parent, the deepest one, preferring data over a
  // reference over an "after" link, then the parent that comes first. Every other link is secondary.
  const primaryLink = new Array(n).fill(null)
  for (let v = 0; v < n; v++) {
    let best = null
    for (const link of inLinks[v]) {
      if (layer[link.u] >= layer[v]) continue
      if (
        !best ||
        link.strength > best.strength ||
        (link.strength === best.strength && (layer[link.u] > layer[best.u] || (layer[link.u] === layer[best.u] && link.u < best.u)))
      ) {
        best = link
      }
    }
    primaryLink[v] = best
  }
  const children = Array.from({ length: n }, () => [])
  for (let v = 0; v < n; v++) if (primaryLink[v]) children[primaryLink[v].u].push(v)
  const isLeaf = (v) => children[v].length === 0

  // 4. Tidy tree, bottom up. A contour maps each layer to the [left, right] extent of a subtree,
  // relative to its root's centre. Subtrees pack side by side as tightly as their contours allow;
  // a parent's leaf children form a grid block beside its subtrees.
  const contour = new Array(n)
  const relX = new Array(n).fill(0)
  const rowY = new Array(n).fill(0)
  const corridor = (unit, from, to) => {
    for (let l = from; l <= to; l++) if (!unit.has(l)) unit.set(l, [-opts.corridor / 2, opts.corridor / 2])
    return unit
  }
  // A grid of leaves in one layer: about leafAspect rows per column, at most leafColumns columns.
  const leafBlock = (members, l, corridorFrom) => {
    const cols = Math.min(opts.leafColumns, Math.ceil(Math.sqrt(members.length / opts.leafAspect)))
    const cellW = Math.max(...members.map((c) => real[c].width))
    const cellH = Math.max(...members.map((c) => real[c].height))
    const width = cols * cellW + (cols - 1) * opts.cellGap
    members.forEach((c, i) => {
      relX[c] = -width / 2 + (i % cols) * (cellW + opts.cellGap) + cellW / 2
      rowY[c] = Math.floor(i / cols) * (cellH + opts.rowGap)
    })
    return { tree: false, members, contour: corridor(new Map([[l, [-width / 2, width / 2]]]), corridorFrom, l - 1) }
  }
  const byDepth = [...Array(n).keys()].sort((p, q) => layer[q] - layer[p] || p - q)
  for (const v of byDepth) {
    const units = []
    for (const c of children[v]) {
      if (isLeaf(c)) continue
      units.push({ tree: true, members: [c], contour: corridor(new Map(contour[c]), layer[v] + 1, layer[c] - 1) })
    }
    const groups = new Map()
    for (const c of children[v]) {
      if (!isLeaf(c)) continue
      if (!groups.has(layer[c])) groups.set(layer[c], [])
      groups.get(layer[c]).push(c)
    }
    for (const l of [...groups.keys()].sort((p, q) => p - q)) units.push(leafBlock(groups.get(l), l, layer[v] + 1))
    const { offsets, contour: packed } = packUnits(units, opts.gapX, true)
    // A single chain below stays straight under its parent; several branches centre under it.
    const trees = units.map((unit, i) => (unit.tree ? offsets[i] : null)).filter((x) => x !== null)
    const anchors = trees.length ? trees : offsets
    const centre = anchors.length ? (Math.min(...anchors) + Math.max(...anchors)) / 2 : 0
    units.forEach((unit, i) => {
      const shift = offsets[i] - centre
      if (unit.tree) relX[unit.members[0]] = shift
      else for (const c of unit.members) relX[c] += shift
    })
    const own = new Map()
    for (const [l, [a, b]] of packed) own.set(l, [a - centre, b - centre])
    own.set(layer[v], [-real[v].width / 2, real[v].width / 2])
    contour[v] = own
  }

  // The roots of the forest pack one by one: the first root's tree, then the other trees from
  // largest to smallest, then roots without children (one leaf block per layer). A root has no
  // parent, so its whole tree may move down while its links to the trees already placed keep
  // pointing down; each takes the depth and the side that keep the picture narrowest.
  const roots = [...Array(n).keys()].filter((v) => !primaryLink[v])
  const subtree = (root) => {
    const list = [root]
    for (let i = 0; i < list.length; i++) list.push(...children[list[i]])
    return list
  }
  const trees = roots.filter((v) => !isLeaf(v)).map((v) => ({ tree: true, members: [v], all: subtree(v), contour: contour[v] }))
  const rootUnits = [...trees.slice(0, 1), ...trees.slice(1).sort((p, q) => q.all.length - p.all.length || p.members[0] - q.members[0])]
  const loneRoots = new Map()
  for (const v of roots) {
    if (!isLeaf(v)) continue
    if (!loneRoots.has(layer[v])) loneRoots.set(layer[v], [])
    loneRoots.get(layer[v]).push(v)
  }
  for (const l of [...loneRoots.keys()].sort((p, q) => p - q)) {
    const block = leafBlock(loneRoots.get(l), l, l)
    rootUnits.push({ ...block, all: block.members })
  }

  // Units linked to each other (not through the first tree) form a cluster that moves down as one.
  const unitOf = new Array(n).fill(-1)
  rootUnits.forEach((unit, i) => unit.all.forEach((m) => (unitOf[m] = i)))
  const clusterOf = rootUnits.map((_, i) => i)
  const findCluster = (i) => (clusterOf[i] === i ? i : (clusterOf[i] = findCluster(clusterOf[i])))
  for (const link of links) {
    const a = unitOf[link.u]
    const b = unitOf[link.v]
    if (a > 0 && b > 0 && findCluster(a) !== findCluster(b)) clusterOf[Math.max(findCluster(a), findCluster(b))] = Math.min(findCluster(a), findCluster(b))
  }
  const clusters = new Map()
  rootUnits.forEach((_, i) => {
    const key = findCluster(i)
    if (!clusters.has(key)) clusters.set(key, [])
    clusters.get(key).push(i)
  })

  const deepest = Math.max(...layer)
  let acc = { contour: new Map(), low: Infinity, high: -Infinity }
  const rootOffsets = new Array(rootUnits.length).fill(0)
  for (const [key, list] of clusters) {
    let highest = 0
    if (key > 0) {
      highest = deepest
      for (const i of list) {
        for (const m of rootUnits[i].all) {
          highest = Math.min(highest, deepest - layer[m])
          for (const link of outLinks[m]) if (unitOf[link.v] === 0) highest = Math.min(highest, layer[link.v] - layer[m] - 1)
        }
      }
      highest = Math.max(0, highest)
    }
    let best = null
    for (let drop = 0; drop <= highest; drop++) {
      const trial = { contour: new Map(acc.contour), low: acc.low, high: acc.high }
      const offsets = []
      let crowding = 0
      for (const i of list) {
        const unit = rootUnits[i]
        const shifted = drop ? new Map([...unit.contour].map(([l, extent]) => [l + drop, extent])) : unit.contour
        const { offset } = placeUnit(trial, shifted, opts.gapX * 2, i > 0)
        commitUnit(trial, shifted, offset)
        offsets.push(offset)
      }
      // Between equally narrow places, take the one whose layers end up least crowded.
      for (const [, [a, b]] of trial.contour) crowding += b - a
      const width = trial.high - trial.low
      if (!best || width < best.width - 0.5 || (width < best.width + 0.5 && crowding < best.crowding - 0.5)) {
        best = { width, crowding, drop, offsets, trial }
      }
    }
    list.forEach((i, k) => {
      rootOffsets[i] = best.offsets[k]
      for (const m of rootUnits[i].all) layer[m] += best.drop
    })
    acc = best.trial
  }
  const cx = new Array(n).fill(0)
  rootUnits.forEach((unit, i) => {
    if (unit.tree) cx[unit.members[0]] = rootOffsets[i]
    else for (const c of unit.members) cx[c] = rootOffsets[i] + relX[c]
  })
  const byLayer = [...Array(n).keys()].sort((p, q) => layer[p] - layer[q] || p - q)
  for (const v of byLayer) if (primaryLink[v]) cx[v] = cx[primaryLink[v].u] + relX[v]

  // 5. y by layer bands; a band is as tall as the tallest card or leaf block in it.
  const layerCount = Math.max(...layer) + 1
  const bandHeight = new Array(layerCount).fill(24)
  for (let v = 0; v < n; v++) bandHeight[layer[v]] = Math.max(bandHeight[layer[v]], rowY[v] + real[v].height)
  const bandTop = []
  let y = 0
  for (let l = 0; l < layerCount; l++) {
    bandTop.push(y)
    y += bandHeight[l] + opts.gapY
  }
  let minX = Infinity
  let maxX = -Infinity
  for (let v = 0; v < n; v++) {
    minX = Math.min(minX, cx[v] - real[v].width / 2)
    maxX = Math.max(maxX, cx[v] + real[v].width / 2)
  }
  const boxes = real.map((node, v) => ({
    id: node.id,
    x: cx[v] - minX - node.width / 2,
    y: bandTop[layer[v]] + rowY[v],
    width: node.width,
    height: node.height,
    layer: layer[v],
  }))

  // 6. Edges: one direct curve each, leaving the bottom of the upper card for the top of the lower one.
  const outEdges = links.map((link) => {
    const s = boxes[link.s]
    const t = boxes[link.t]
    const sx = s.x + s.width / 2
    const tx = t.x + t.width / 2
    let points
    if (s.layer < t.layer) points = [[sx, s.y + s.height], [tx, t.y]]
    else if (s.layer > t.layer) points = [[sx, s.y], [tx, t.y + t.height]]
    else {
      const dip = Math.max(s.y + s.height, t.y + t.height) + opts.gapY * 0.45
      points = [[sx, s.y + s.height], [(sx + tx) / 2, dip], [tx, t.y + t.height]]
    }
    return { id: link.edge.id, points, secondary: primaryLink[link.v] !== link }
  })

  return {
    nodes: boxes,
    edges: outEdges,
    width: Math.max(0, maxX - minX),
    height: y - opts.gapY,
    size: n,
    rootId: roots.length ? real[roots[0]].id : null,
  }
}

/**
 * Where a unit goes beside the packed ones: as close as its contour allows on the right, or with
 * `twoSided` on the left when that keeps the total width smaller. Returns {offset, width}.
 */
function placeUnit(acc, contour, gap, twoSided) {
  let right = -Infinity
  let left = Infinity
  for (const [l, [a, b]] of contour) {
    const existing = acc.contour.get(l)
    if (!existing) continue
    right = Math.max(right, existing[1] - a + gap)
    left = Math.min(left, existing[0] - b - gap)
  }
  const fallback = acc.contour.size ? (acc.low + acc.high) / 2 : 0
  if (right === -Infinity) right = fallback
  if (left === Infinity) left = fallback
  const width = (offset) => {
    let lo = acc.low
    let hi = acc.high
    for (const [, [a, b]] of contour) {
      lo = Math.min(lo, a + offset)
      hi = Math.max(hi, b + offset)
    }
    return hi - lo
  }
  if (twoSided && acc.contour.size && width(left) < width(right)) return { offset: left, width: width(left) }
  return { offset: right, width: width(right) }
}

function commitUnit(acc, contour, offset) {
  for (const [l, [a, b]] of contour) {
    const existing = acc.contour.get(l)
    acc.contour.set(l, existing ? [Math.min(existing[0], a + offset), Math.max(existing[1], b + offset)] : [a + offset, b + offset])
    acc.low = Math.min(acc.low, a + offset)
    acc.high = Math.max(acc.high, b + offset)
  }
}

/** Packs units one after another; returns the offset of each and the combined contour. */
function packUnits(units, gap, twoSided = false) {
  const acc = { contour: new Map(), low: Infinity, high: -Infinity }
  const offsets = units.map((unit) => {
    const { offset } = placeUnit(acc, unit.contour, gap, twoSided)
    commitUnit(acc, unit.contour, offset)
    return offset
  })
  return { offsets, contour: acc.contour }
}

/** Places components: the larger ones side by side, the small ones in a wrapped block to their right. */
function pack(components, opts) {
  const main = components.filter((c) => c.size > opts.smallComponent)
  const small = components.filter((c) => c.size <= opts.smallComponent)
  const nodes = []
  const edges = []
  const place = (component, dx, dy) => {
    for (const node of component.nodes) nodes.push({ ...node, x: node.x + dx, y: node.y + dy })
    for (const edge of component.edges) edges.push({ ...edge, points: edge.points.map(([x, y]) => [x + dx, y + dy]) })
  }

  let x = 0
  let mainHeight = 0
  for (const component of main) {
    place(component, x, 0)
    x += component.width + opts.componentGap
    mainHeight = Math.max(mainHeight, component.height)
  }
  let width = main.length ? x - opts.componentGap : 0
  let height = mainHeight

  if (small.length) {
    const gap = opts.gapX + 8
    const area = small.reduce((sum, c) => sum + (c.width + gap) * (c.height + gap), 0)
    const widest = Math.max(...small.map((c) => c.width))
    const rowWidth = Math.max(widest, Math.sqrt(area) * 1.4)
    // Wrap the small components into a block first, then find a place for the block.
    const spots = []
    let cx = 0
    let cy = 0
    let rowHeight = 0
    let blockWidth = 0
    for (const component of small) {
      if (cx > 0 && cx + component.width > rowWidth) {
        cx = 0
        cy += rowHeight + gap
        rowHeight = 0
      }
      spots.push([cx, cy])
      cx += component.width + gap
      rowHeight = Math.max(rowHeight, component.height)
      blockWidth = Math.max(blockWidth, cx - gap)
    }
    const blockHeight = cy + rowHeight
    // An empty corner on the right of the main graph is the first choice; beside it is the fallback.
    let origin = main.length ? [width + opts.componentGap, 0] : [0, 0]
    if (main.length && blockWidth <= width) {
      const left = width - blockWidth
      const clear = (top) =>
        nodes.every((node) => node.x + node.width + gap <= left || node.y >= top + blockHeight + gap || node.y + node.height + gap <= top)
      const tops = [0, ...nodes.map((node) => node.y + node.height + gap)].filter((top) => top + blockHeight <= height).sort((a, b) => a - b)
      const top = tops.find(clear)
      if (top !== undefined) origin = [left, top]
    }
    small.forEach((component, i) => place(component, origin[0] + spots[i][0], origin[1] + spots[i][1]))
    width = Math.max(width, origin[0] + blockWidth)
    height = Math.max(height, origin[1] + blockHeight)
  }
  return { nodes, edges, width, height, rootId: (main[0] || small[0])?.rootId ?? null }
}

/**
 * SVG path through route points: straight where a segment is vertical, otherwise a curve
 * that leaves and arrives vertically.
 */
export function edgePath(points) {
  if (!points.length) return ''
  let d = `M${round(points[0][0])},${round(points[0][1])}`
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1]
    const [x1, y1] = points[i]
    if (Math.abs(x1 - x0) < 0.5) d += ` L${round(x1)},${round(y1)}`
    else {
      const my = (y0 + y1) / 2
      d += ` C${round(x0)},${round(my)} ${round(x1)},${round(my)} ${round(x1)},${round(y1)}`
    }
  }
  return d
}

/** Point halfway along a route, for an edge label. */
export function edgeMidpoint(points) {
  if (!points.length) return [0, 0]
  if (points.length === 2 || points.length % 2 === 0) {
    const i = Math.floor(points.length / 2)
    const [x0, y0] = points[i - 1]
    const [x1, y1] = points[i]
    return [(x0 + x1) / 2, (y0 + y1) / 2]
  }
  return points[Math.floor(points.length / 2)]
}

function round(value) {
  return Math.round(value * 10) / 10
}

/**
 * Everything upstream and downstream of a node. Data and reference edges are followed
 * all the way; an "after" edge is position in time, so only its direct neighbour is included.
 */
export function lineage(nodeId, edges) {
  const up = new Set()
  const down = new Set()
  if (!nodeId) return { up, down }
  const parents = new Map()
  const children = new Map()
  for (const edge of edges) {
    if (edge.source === edge.target) continue
    if (edge.kind === 'after') {
      if (edge.target === nodeId) up.add(edge.source)
      if (edge.source === nodeId) down.add(edge.target)
      continue
    }
    if (!children.has(edge.source)) children.set(edge.source, [])
    children.get(edge.source).push(edge.target)
    if (!parents.has(edge.target)) parents.set(edge.target, [])
    parents.get(edge.target).push(edge.source)
  }
  const walk = (start, next, into) => {
    const stack = [start]
    while (stack.length) {
      const v = stack.pop()
      for (const u of next.get(v) || []) {
        if (u === nodeId || into.has(u)) continue
        into.add(u)
        stack.push(u)
      }
    }
  }
  walk(nodeId, parents, up)
  walk(nodeId, children, down)
  return { up, down }
}

const HIDDEN_STATUSES = new Set(['failed', 'killed'])

/**
 * Applies the toolbar switches. systems: {cryosparc, relion, code} (false hides that system);
 * hideFailed hides failed and killed jobs. A hidden node between two visible ones is replaced by a
 * bridging edge (`bridged: true`) with the weakest kind on the hidden path. The query does not hide
 * anything: `matches` lists the visible nodes whose identifier, type, or title contains it.
 */
export function filterGraph(nodes, edges, { systems = {}, hideFailed = false, query = '' } = {}) {
  const hidden = new Set()
  for (const node of nodes) {
    if (systems[node.system] === false) hidden.add(node.id)
    else if (hideFailed && !node.outside && HIDDEN_STATUSES.has(node.status)) hidden.add(node.id)
  }
  const visibleNodes = nodes.filter((node) => !hidden.has(node.id))
  const known = new Set(nodes.map((node) => node.id))
  const kept = []
  const direct = new Set()
  const outgoing = new Map()
  for (const edge of edges) {
    if (!known.has(edge.source) || !known.has(edge.target)) continue
    if (!outgoing.has(edge.source)) outgoing.set(edge.source, [])
    outgoing.get(edge.source).push(edge)
    if (!hidden.has(edge.source) && !hidden.has(edge.target)) {
      kept.push(edge)
      direct.add(`${edge.source}>${edge.target}`)
    }
  }

  const bridges = []
  if (hidden.size) {
    for (const node of visibleNodes) {
      // Best strength with which each hidden node and each visible end is reached from this node.
      const reached = new Map()
      const ends = new Map()
      const stack = []
      for (const edge of outgoing.get(node.id) || []) {
        if (hidden.has(edge.target)) stack.push([edge.target, STRENGTH[edge.kind] ?? 0])
      }
      while (stack.length) {
        const [v, strength] = stack.pop()
        if ((reached.get(v) ?? -1) >= strength) continue
        reached.set(v, strength)
        for (const edge of outgoing.get(v) || []) {
          const next = Math.min(strength, STRENGTH[edge.kind] ?? 0)
          if (hidden.has(edge.target)) stack.push([edge.target, next])
          else if (edge.target !== node.id && (ends.get(edge.target) ?? -1) < next) ends.set(edge.target, next)
        }
      }
      for (const [target, strength] of ends) {
        if (direct.has(`${node.id}>${target}`)) continue
        bridges.push({ id: `bridge:${node.id}>${target}`, source: node.id, target, kind: KIND_BY_STRENGTH[strength], label: null, bridged: true })
      }
    }
  }

  const needle = String(query || '').trim().toLowerCase()
  const matches = needle
    ? visibleNodes
        .filter((node) => [node.label, node.type, node.type_title, node.title].some((value) => String(value || '').toLowerCase().includes(needle)))
        .map((node) => node.id)
    : []

  return { nodes: visibleNodes, edges: [...kept, ...bridges], matches, hiddenCount: hidden.size }
}

/**
 * Orders search matches: an exact label match first (case ignored), then labels that start with
 * the query, then the rest. Each group is in reading order (top to bottom, then left to right).
 * `nodes` and `boxes` are maps from id to the node and to its laid-out box.
 */
export function rankMatches(ids, query, nodes, boxes) {
  const needle = String(query || '').trim().toLowerCase()
  const rank = (id) => {
    const label = String(nodes.get(id)?.label || '').toLowerCase()
    if (label === needle) return 0
    return label.startsWith(needle) ? 1 : 2
  }
  return ids
    .filter((id) => boxes.has(id))
    .map((id) => ({ id, rank: rank(id), box: boxes.get(id) }))
    .sort((a, b) => a.rank - b.rank || a.box.y - b.box.y || a.box.x - b.box.x)
    .map((entry) => entry.id)
}

/**
 * How far to move the view so the picture does not jump when a refresh changes the layout.
 * The anchor is the preferred node (the selected one) when both layouts have it, else the node
 * nearest `centre` (a point in the old layout's coordinates) that both layouts have.
 * Returns {id, dx, dy}: the anchor's move in layout units, or null when no node is shared.
 * `previous` and `next` are layouts with a `byId` map.
 */
export function anchorShift(previous, next, centre, preferredId = null) {
  if (!previous || !next) return null
  let id = preferredId && previous.byId.has(preferredId) && next.byId.has(preferredId) ? preferredId : null
  if (!id) {
    let best = Infinity
    for (const box of previous.nodes) {
      if (!next.byId.has(box.id)) continue
      const distance = Math.hypot(box.x + box.width / 2 - centre[0], box.y + box.height / 2 - centre[1])
      if (distance < best) {
        best = distance
        id = box.id
      }
    }
  }
  if (!id) return null
  const a = previous.byId.get(id)
  const b = next.byId.get(id)
  return { id, dx: b.x - a.x, dy: b.y - a.y }
}
