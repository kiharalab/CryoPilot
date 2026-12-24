// The panel state the server keeps for a session, and how it maps onto this
// browser: which viewer requests bring the viewer to a stored state, and
// whether what this browser shows differs from the stored state (then it is
// reported). Pure functions without imports, so node tests can load them.

/** The workbench tabs the stored state can name. */
export const TABS = ['viewer', 'maps', 'workflow', 'daq', 'sequence', 'msa', 'files']

/** A layer can be stored when another browser can load it: this server's API or an https download. */
export function storableUrl(url) {
  return typeof url === 'string' && (url.startsWith('/api/') || url.startsWith('https://'))
}

function finite(value) {
  return typeof value === 'number' && Number.isFinite(value)
}

function round(value, digits = 3) {
  const scale = 10 ** digits
  return Math.round(value * scale) / scale
}

/** A viewer layer (controller snapshot) as the server stores it, or null for one it cannot keep. */
export function storedLayer(layer, source = 'user') {
  if (!layer || !storableUrl(layer.url) || (layer.kind !== 'structure' && layer.kind !== 'volume')) return null
  const out = { key: layer.key, kind: layer.kind, url: layer.url, label: layer.label || '', visible: layer.visible !== false, source }
  if (layer.format) out.format = layer.format
  if (layer.status === 'ready' || layer.status === 'error') out.status = layer.status
  if (layer.kind === 'volume') {
    if (finite(layer.color)) out.color = layer.color
    if (finite(layer.sigma)) out.sigma = round(layer.sigma, 3)
    if (finite(layer.opacity)) out.opacity = layer.opacity
    if (layer.style) out.style = layer.style
  } else {
    if (layer.colorMode) out.colorMode = layer.colorMode
    if (layer.style) out.style = layer.style
    if (layer.requestColor === 'daq' || layer.daq) {
      out.color = 'daq'
      if (Array.isArray(layer.daqDomain)) out.daqDomain = layer.daqDomain
    }
  }
  return out
}

/** The viewer request that loads a stored layer. */
export function layerRequest(layer) {
  const request = { kind: layer.kind, key: layer.key, url: layer.url, label: layer.label || undefined }
  if (layer.format) request.format = layer.format
  if (layer.style) request.style = layer.style
  if (layer.kind === 'volume') {
    if (finite(layer.sigma)) request.sigma = layer.sigma
    else if (finite(layer.level)) request.level = layer.level
    if (layer.color !== undefined && layer.color !== null) request.color = layer.color
    if (finite(layer.opacity)) request.opacity = layer.opacity
  } else if (layer.color === 'daq') {
    request.color = 'daq'
    if (Array.isArray(layer.daqDomain)) request.daqDomain = layer.daqDomain
  }
  return request
}

/**
 * The viewer requests that take the scene to the stored viewer state.
 *   target    stored viewer state {layers, focus_request}
 *   scene     the controller's layers
 *   inflight  Map key -> url of loads asked for and not yet in the scene
 *   focusDone the id of the focus request already carried out
 * Layers dropped on the canvas (blob: URLs) are never removed: they stay in their browser.
 * Returns {requests, loads: [key], focus}.
 */
export function viewerPlan(target, scene, inflight = new Map(), focusDone = null) {
  const wanted = Array.isArray(target?.layers) ? target.layers : []
  const current = new Map((scene || []).map((layer) => [layer.key, layer]))
  const keys = new Set(wanted.map((layer) => layer.key))
  const requests = []
  const loads = []
  for (const layer of scene || []) {
    if (!keys.has(layer.key) && storableUrl(layer.url) && !inflight.has(layer.key)) requests.push({ kind: 'remove', key: layer.key })
  }
  for (const layer of wanted) {
    const shown = current.get(layer.key)
    if (inflight.get(layer.key) === layer.url) continue
    if (!shown || shown.url !== layer.url) {
      requests.push(layerRequest(layer))
      loads.push(layer.key)
      continue
    }
    requests.push(...layerTweaks(layer, shown))
  }
  let focus = null
  const request = target?.focus_request
  if (request?.id && request.id !== focusDone) {
    focus = request.id
    requests.push({ kind: 'focus', key: request.key, chain: request.chain, start: request.start ?? null, end: request.end ?? null })
  }
  return { requests, loads, focus }
}

/** Visibility, colouring, and contour of a loaded layer that differ from the stored layer. */
export function layerTweaks(layer, shown) {
  if (!shown || shown.status !== 'ready') return []
  const tweaks = []
  if ((shown.visible !== false) !== (layer.visible !== false)) tweaks.push({ kind: 'visible', key: layer.key, visible: layer.visible !== false })
  if (layer.kind === 'structure' && layer.colorMode && layer.colorMode !== shown.colorMode && (shown.colorModes || []).includes(layer.colorMode)) {
    tweaks.push({ kind: 'color', key: layer.key, mode: layer.colorMode })
  }
  const sigma = layer.kind === 'volume' ? storedSigma(layer, shown) : null
  if (finite(sigma) && finite(shown.sigma) && Math.abs(sigma - shown.sigma) > 0.005) {
    tweaks.push({ kind: 'level', key: layer.key, sigma })
  }
  return tweaks
}

/**
 * The level of a stored map in σ of the loaded map. The agent may give an absolute level
 * instead; it is converted with the loaded grid's statistics, as a new load does.
 */
export function storedSigma(layer, shown) {
  if (finite(layer.sigma)) return layer.sigma
  const stats = shown?.stats
  if (finite(layer.level) && finite(stats?.mean) && finite(stats?.sigma) && stats.sigma > 0) {
    return round((layer.level - stats.mean) / stats.sigma, 2)
  }
  return null
}

function comparableLayer(layer) {
  const out = { key: layer.key, kind: layer.kind, url: layer.url, visible: layer.visible !== false }
  for (const name of ['colorMode', 'style', 'color', 'opacity']) if (layer[name] !== undefined) out[name] = layer[name]
  if (finite(layer.sigma)) out.sigma = round(layer.sigma, 2)
  return out
}

function comparableResidue(residue) {
  return residue ? { chain: residue.chain, resnum: residue.resnum, icode: residue.icode || '' } : null
}

/** The parts of the panels that a browser reports, in a form two browsers agree on. */
export function comparable(panels) {
  const out = {}
  if ('viewer' in panels) {
    const viewer = panels.viewer || {}
    out.viewer = {
      layers: (viewer.layers || []).map(comparableLayer),
      focus: comparableResidue(viewer.focus),
      selection: (viewer.selection?.residues || []).map(comparableResidue),
    }
  }
  if ('daq' in panels) out.daq = panels.daq ? { path: panels.daq.path, metric: panels.daq.metric || 'aa_mean', shown: Boolean(panels.daq.shown), follow_latest: Boolean(panels.daq.follow_latest) } : null
  for (const name of ['sequence', 'msa']) {
    if (!(name in panels)) continue
    const panel = panels[name]
    out[name] = panel ? { root: panel.root, path: panel.path, cursor: panel.cursor || null } : null
  }
  if ('tab' in panels) out.tab = panels.tab || null
  return out
}

/**
 * Whether this browser's panels should be sent: they differ from the stored state, or a
 * layer finished loading (or failed) here that the stored state still lists as loading.
 */
export function needsReport(local, stored) {
  const mine = comparable(local)
  const theirs = comparable(Object.fromEntries(Object.keys(local).map((key) => [key, key === 'tab' ? stored?.tab : stored?.[key]])))
  if (JSON.stringify(mine) !== JSON.stringify(theirs)) return true
  const storedLayers = new Map((stored?.viewer?.layers || []).map((layer) => [layer.key, layer]))
  return (local.viewer?.layers || []).some((layer) => layer.status && storedLayers.get(layer.key)?.status !== layer.status)
}
