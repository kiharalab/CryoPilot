// Mol* controller. The prebuilt viewer (window.molstar, loaded by index.html)
// does the rendering; this module drives it through viewer.plugin so the
// panel can treat maps and models as keyed layers: add, restyle, hide,
// focus, remove. Nothing here imports Mol* modules into the bundle; the few
// Mol* classes it needs come from `lib` (window.molstar.lib in the app).

/**
 * Map colours, assigned in this order to the maps of a scene. A colour stays
 * with its map; removing one map never repaints the others. Validated as a
 * categorical set against both viewer backgrounds.
 */
export const MAP_COLORS = [
  { name: 'Blue', value: 0x3987e5 },
  { name: 'Orange', value: 0xd95926 },
  { name: 'Teal', value: 0x199e70 },
  { name: 'Amber', value: 0xc98500 },
  { name: 'Pink', value: 0xd55181 },
  { name: 'Green', value: 0x008300 },
  { name: 'Violet', value: 0x9085e9 },
]
/** Used once every palette colour is taken, and for maps shown behind a coloured model. */
export const MAP_NEUTRAL = { name: 'Grey', value: 0x9aa1a9 }

/** B-factor range that the DAQ colouring spans: low scores red, high scores blue. */
export const DAQ_DOMAIN = [-1.5, 1.5]
const DAQ_FALLBACK = { low: 0xe34948, mid: 0xf0efec, high: 0x2a78d6 }

/** Mol* viewport buttons that appear with the full Mol* controls only. */
const VIEWPORT_FLAGS = ['ShowReset', 'ShowScreenshotControls', 'ShowControls', 'ShowSettings', 'ShowSelectionMode']

/** How a model's polymer is drawn: the Mol* representations for each style. */
export const MODEL_STYLES = {
  cartoon: ['cartoon'],
  sticks: ['ball-and-stick'],
  both: ['cartoon', 'ball-and-stick'],
  putty: ['putty'],
  spacefill: ['spacefill'],
  surface: ['molecular-surface'],
}

export const MODEL_STYLE_OPTIONS = [
  { value: 'cartoon', label: 'Cartoon' },
  { value: 'sticks', label: 'Sticks' },
  { value: 'both', label: 'Cartoon and sticks' },
  { value: 'putty', label: 'Putty' },
  { value: 'spacefill', label: 'Spheres' },
  { value: 'surface', label: 'Surface' },
]

/**
 * How a model's polymer is coloured: the Mol* colour theme for each mode. DAQ and B-factor
 * read the same column, so a model offers one or the other (see colorModes).
 */
const COLOR_THEMES = {
  chain: 'chain-id',
  entity: 'entity-id',
  secondary: 'secondary-structure',
  rainbow: 'sequence-id',
  residue: 'residue-name',
  hydrophobicity: 'hydrophobicity',
  element: 'element-symbol',
  plddt: 'plddt-confidence',
}

export const MODEL_COLOR_OPTIONS = [
  { value: 'chain', label: 'Chain' },
  { value: 'daq', label: 'DAQ score' },
  { value: 'bfactor', label: 'B-factor' },
  { value: 'plddt', label: 'pLDDT' },
  { value: 'entity', label: 'Entity' },
  { value: 'secondary', label: 'Secondary structure' },
  { value: 'rainbow', label: 'Rainbow, N to C' },
  { value: 'residue', label: 'Residue' },
  { value: 'hydrophobicity', label: 'Hydrophobicity' },
  { value: 'element', label: 'Element' },
]

/** The parts of a model besides its polymer, each drawn while its group is shown. */
const STRUCTURE_PARTS = [
  { component: 'ligand', type: 'ball-and-stick', group: 'ligands' },
  { component: 'non-standard', type: 'ball-and-stick', group: 'ligands' },
  { component: 'branched', type: 'carbohydrate', group: 'ligands' },
  { component: 'ion', type: 'ball-and-stick', group: 'ligands' },
  { component: 'lipid', type: 'ball-and-stick', group: 'ligands' },
  { component: 'water', type: 'ball-and-stick', group: 'waters' },
]
const DEFAULT_PARTS = { ligands: true, waters: false }

/** Map surfaces: the Mol* isosurface visual for each style. */
export const MAP_STYLES = { surface: 'solid', mesh: 'wireframe' }
/** Opacity of a map's second, lower contour level. */
export const OUTER_OPACITY = 0.25
/** Distance in Å from the models within which a zoned map is drawn. */
export const ZONE_RADIUS = { min: 1, max: 8, default: 3 }

/** Creates the Mol* viewer in `host` with its own chrome hidden. */
export async function createViewer(host, { background } = {}) {
  const molstar = window.molstar
  if (!molstar?.Viewer || !molstar.lib) {
    throw new Error('The Mol* bundle did not load. Rebuild the frontend and reload the page.')
  }
  const { PluginConfig } = molstar.lib.plugin
  return molstar.Viewer.create(host, {
    layoutIsExpanded: false,
    layoutShowControls: false,
    layoutShowRemoteState: false,
    layoutShowSequence: true,
    layoutShowLog: false,
    layoutShowLeftPanel: true,
    collapseLeftPanel: true,
    collapseRightPanel: false,
    viewportShowReset: false,
    viewportShowScreenshotControls: false,
    viewportShowControls: false,
    viewportShowSettings: false,
    viewportShowSelectionMode: false,
    viewportShowExpand: false,
    viewportShowToggleFullscreen: false,
    viewportShowAnimation: false,
    viewportShowTrajectoryControls: false,
    viewportBackgroundColor: background,
    volumeStreamingDisabled: true,
    pdbProvider: 'rcsb',
    emdbProvider: 'rcsb',
    config: [
      [PluginConfig.Viewport.ShowIllumination, false],
      [PluginConfig.Viewport.ShowXR, 'never'],
    ],
  })
}

/** "#f7f8f9" or a CSS custom property name -> 0xf7f8f9; null when unreadable. */
export function parseColor(value) {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value !== 'string') return null
  const text = value.startsWith('--') ? readCssVariable(value) : value.trim()
  const match = /^#?([0-9a-f]{6})$/i.exec(text || '')
  return match ? parseInt(match[1], 16) : null
}

export function readCssVariable(name) {
  if (typeof document === 'undefined' || !document.documentElement || typeof getComputedStyle !== 'function') return ''
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export function colorToHex(value) {
  return `#${(value >>> 0).toString(16).padStart(6, '0').slice(-6)}`
}

/** "8G3K" -> PDB entry, "EMD-29700" or "29700" -> EMDB entry, anything else -> null. */
export function parseEntryId(text) {
  const value = String(text || '').trim().toUpperCase()
  const emdb = /^(?:EMD[-_]?)(\d{4,6})$/.exec(value) || /^(\d{5,6})$/.exec(value)
  if (emdb) return { kind: 'emdb', id: `EMD-${emdb[1]}`, number: emdb[1] }
  if (/^[0-9][A-Z0-9]{3}$/.test(value)) return { kind: 'pdb', id: value }
  return null
}

/** The viewer request that opens a public PDB or EMDB entry. */
export function entryRequest(entry) {
  if (entry.kind === 'pdb') {
    return {
      kind: 'structure',
      key: `pdb:${entry.id}`,
      label: entry.id,
      url: `https://models.rcsb.org/${entry.id}.bcif`,
      format: 'mmcif',
      color: 'chain',
    }
  }
  return {
    kind: 'volume',
    key: `emdb:${entry.number}`,
    label: entry.id,
    url: `https://maps.rcsb.org/em/emd-${entry.number}/cell?detail=4`,
    format: 'dscif',
    entryId: entry.id,
  }
}

const DROPPED_MAP = /\.(mrc|map|ccp4)(\.gz)?$/i
const DROPPED_MODEL = /\.(pdb|ent|cif|mmcif|bcif)(\.gz)?$/i
/** What the viewer says when a dropped file is neither a map nor a model. */
const DROP_HANDLER = 'cryopilot-layers'
export const DROP_HINT = 'Drop a map (.mrc, .map, .ccp4) or a model (.pdb, .cif, .bcif).'

/**
 * The viewer request for a file dropped on the viewer, without its url, or null when the viewer
 * does not open that kind of file. The key comes from the file, so dropping the same file again
 * replaces its layer, and the label carries the name the format is read from.
 */
export function dropRequest(file) {
  const name = file?.name || ''
  const kind = DROPPED_MAP.test(name) ? 'volume' : DROPPED_MODEL.test(name) ? 'structure' : null
  if (!kind) return null
  return { kind, key: `drop:${name}:${file.size}:${file.lastModified}`, label: name }
}

function fileName(request) {
  if (request.label) return request.label
  try {
    const url = new URL(request.url, 'http://localhost')
    const path = url.searchParams.get('path') || url.searchParams.get('name') || url.pathname
    return path.split('/').filter(Boolean).pop() || request.url
  } catch {
    return request.url
  }
}

/** The text the format is guessed from: the label plus the file path in the URL. */
function nameHints(request) {
  let path = ''
  try {
    const url = new URL(request.url, 'http://localhost')
    path = `${url.pathname} ${url.searchParams.get('path') || ''} ${url.searchParams.get('name') || ''}`
  } catch {
    path = request.url || ''
  }
  return `${request.label || ''} ${path}`.toLowerCase()
}

/** The format named by the request, else read from the name, else from the text: mmCIF starts with data_. */
function structureFormat(request, payload) {
  if (request.format) return request.format
  if (/\.(bcif|cif|mmcif)(\.gz)?\b/.test(nameHints(request))) return 'mmcif'
  if (typeof payload !== 'string') return 'mmcif'
  return /^\s*(#[^\n]*\n\s*)*data_/.test(payload.slice(0, 4096)) ? 'mmcif' : 'pdb'
}

/** An error the panel shows as a toast: `title` plus the reason as `detail`. */
function failure(title, cause) {
  const detail = cause?.message || (cause ? String(cause) : '')
  const error = new Error(detail ? `${title}: ${detail}` : title)
  error.title = title
  error.detail = detail
  return error
}

function round(value, digits = 1) {
  const factor = 10 ** digits
  return Math.round(value * factor) / factor
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value))
}

function defaultValues(params) {
  const values = {}
  for (const [name, param] of Object.entries(params || {})) {
    if (!param?.isOptional) values[name] = param?.defaultValue
  }
  return values
}

async function readBytes(url) {
  let response
  try {
    response = await fetch(url, { credentials: 'same-origin' })
  } catch (err) {
    const host = /^https?:/i.test(url) ? new URL(url).host : 'the CryoPilot server'
    throw new Error(`could not reach ${host} (${err.message})`)
  }
  if (!response.ok) {
    let message = `the server answered ${response.status}`
    try {
      const body = await response.clone().json()
      message = body.error || body.message || message
    } catch {
      // not JSON; keep the status line
    }
    throw new Error(message)
  }
  let bytes = new Uint8Array(await response.arrayBuffer())
  // Gzipped files (.mrc.gz, .pdb.gz) arrive compressed unless the server set Content-Encoding.
  if (bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
    bytes = new Uint8Array(await new Response(stream).arrayBuffer())
  }
  return bytes
}

// --------------------------------------------------------------- map zone
/**
 * Grid index (i, j, k) -> Cartesian Å as a column-major 4x4 matrix, the same transform as
 * Mol*'s Grid.getGridToCartesianTransform for its two kinds of grid.
 */
export function gridToCartesian(grid) {
  const transform = grid.transform
  if (transform.kind === 'matrix') return Array.from(transform.matrix)
  const matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  if (transform.kind !== 'spacegroup') return matrix
  const dims = grid.cells.space.dimensions
  const { min, max } = transform.fractionalBox
  const fractional = transform.cell.fromFractional
  // fromFractional · translate(box min) · scale(box size / dimensions)
  for (let axis = 0; axis < 3; axis++) {
    const step = (max[axis] - min[axis]) / dims[axis]
    for (let row = 0; row < 4; row++) matrix[axis * 4 + row] = fractional[axis * 4 + row] * step
  }
  for (let row = 0; row < 4; row++) {
    matrix[12 + row] = fractional[row] * min[0] + fractional[4 + row] * min[1] + fractional[8 + row] * min[2] + fractional[12 + row]
  }
  return matrix
}

/** The inverse of an affine column-major 4x4 matrix as rows [[r00 r01 r02 t0], ...], or null. */
function invertAffine(m) {
  const [a, b, c, d, e, f, g, h, i] = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]]
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  if (!det) return null
  const rows = [
    [e * i - f * h, c * h - b * i, b * f - c * e],
    [f * g - d * i, a * i - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ].map((row) => row.map((value) => value / det))
  return rows.map((row) => [...row, -(row[0] * m[12] + row[1] * m[13] + row[2] * m[14])])
}

/**
 * Marks the voxels of a grid within `radius` Å of any atom. `grid` is {dims, matrix, size,
 * offset(i, j, k)}: the index dimensions, the grid-to-Cartesian matrix, the number of values,
 * and the data offset of an index. `atoms` holds x, y, z for each atom.
 */
export function zoneMask(grid, atoms, radius) {
  const { dims, matrix: m, size, offset } = grid
  const mask = new Uint8Array(size)
  const inverse = invertAffine(m)
  if (!inverse || !(radius > 0)) return mask
  const r2 = radius * radius
  const reach = inverse.map((row) => radius * Math.hypot(row[0], row[1], row[2]))
  const [nx, ny, nz] = dims
  // Along a grid row the squared distance is a quadratic in i, so each row's span is solved directly.
  const [ax, ay, az] = [m[0], m[1], m[2]]
  const aa = ax * ax + ay * ay + az * az
  const step = nx > 1 ? offset(1, 0, 0) - offset(0, 0, 0) : 1
  for (let n = 0; n + 2 < atoms.length; n += 3) {
    const x = atoms[n]
    const y = atoms[n + 1]
    const z = atoms[n + 2]
    const gi = inverse[0][0] * x + inverse[0][1] * y + inverse[0][2] * z + inverse[0][3]
    const gj = inverse[1][0] * x + inverse[1][1] * y + inverse[1][2] * z + inverse[1][3]
    const gk = inverse[2][0] * x + inverse[2][1] * y + inverse[2][2] * z + inverse[2][3]
    const i0 = Math.max(0, Math.ceil(gi - reach[0]))
    const i1 = Math.min(nx - 1, Math.floor(gi + reach[0]))
    const j0 = Math.max(0, Math.ceil(gj - reach[1]))
    const j1 = Math.min(ny - 1, Math.floor(gj + reach[1]))
    const k0 = Math.max(0, Math.ceil(gk - reach[2]))
    const k1 = Math.min(nz - 1, Math.floor(gk + reach[2]))
    for (let k = k0; k <= k1; k++) {
      for (let j = j0; j <= j1; j++) {
        const bx = m[4] * j + m[8] * k + m[12] - x
        const by = m[5] * j + m[9] * k + m[13] - y
        const bz = m[6] * j + m[10] * k + m[14] - z
        const ab = ax * bx + ay * by + az * bz
        const disc = ab * ab - aa * (bx * bx + by * by + bz * bz - r2)
        if (disc < 0) continue
        const root = Math.sqrt(disc)
        const lo = Math.max(i0, Math.ceil((-ab - root) / aa))
        const hi = Math.min(i1, Math.floor((-ab + root) / aa))
        for (let i = lo, o = offset(lo, j, k); i <= hi; i++, o += step) mask[o] = 1
      }
    }
  }
  return mask
}

/**
 * A copy of a Mol* volume with every voxel farther than `radius` Å from the atoms set to the
 * map's minimum. The statistics stay those of the whole map, so σ levels keep their meaning.
 */
export function zonedVolume(volume, atoms, radius) {
  const { grid } = volume
  const { space, data } = grid.cells
  const mask = zoneMask(
    { dims: space.dimensions, matrix: gridToCartesian(grid), size: data.length, offset: (i, j, k) => space.dataOffset(i, j, k) },
    atoms,
    radius,
  )
  const floor = grid.stats.min
  const values = new Float32Array(data.length)
  for (let index = 0; index < data.length; index++) values[index] = mask[index] ? data[index] : floor
  // Mol* keeps derived data, such as the map's GPU texture, in the property stores: the copy
  // needs its own, or it is drawn from the whole map's texture.
  const CustomProperties = volume.customProperties?.constructor
  return {
    ...volume,
    grid: { ...grid, cells: { ...grid.cells, data: values } },
    customProperties: CustomProperties ? new CustomProperties() : volume.customProperties,
    _propertyData: {},
    _localPropertyData: {},
  }
}

/** Zoned volumes waiting for, or held by, the zone transform: token -> volume. */
const zoneVolumes = new Map()
const zoneTransformers = new WeakMap()

/**
 * A Mol* state transform from a map to the same map, or to the zoned copy that its token names.
 * Made once per Mol* bundle: Mol* expects a transform name to be registered only once.
 */
function zoneTransformer(lib) {
  const { PluginStateTransform, PluginStateObject: SO } = lib.plugin
  if (!zoneTransformers.has(PluginStateTransform)) {
    const transformer = PluginStateTransform.BuiltIn({
      name: 'cryopilot-map-zone',
      display: { name: 'Zone', description: 'The map near the models.' },
      from: SO.Volume.Data,
      to: SO.Volume.Data,
      params: () => ({ token: { type: 'text', defaultValue: '', isHidden: true } }),
    })({
      apply({ a, params }) {
        const zoned = zoneVolumes.get(params.token)
        return new SO.Volume.Data(zoned || a.data, { label: a.label, description: zoned ? 'Near the models' : a.description })
      },
    })
    zoneTransformers.set(PluginStateTransform, transformer)
  }
  return zoneTransformers.get(PluginStateTransform)
}

/**
 * Wraps a Mol* plugin. `lib` is window.molstar.lib (or the same shape built
 * from molstar/lib modules in tests). `onError` receives the errors of work the
 * panel did not ask for, such as files dropped on the canvas.
 *
 * Layers are snapshots: {key, kind:'volume'|'structure', label, status, visible,
 *   volume:  color, sigma, opacity, stats:{min,max,mean,sigma}, range:[lo,hi], style:'surface'|'mesh',
 *            zone:{on, radius}, outer:null|{sigma} (a second, see-through level)
 *   structure: style (MODEL_STYLES), colorMode, colorModes (the modes this model offers), daq,
 *            daqDomain, bDomain, chains:[{id, visible}], parts:{ligands, waters}, partGroups (the parts it has)}
 * The snapshot also carries the scene's slab: the percentage of the scene's depth that is drawn.
 */
/** What a layer was loaded from, kept so the panel state can name it and another browser can load it. */
function layerSource(request) {
  const source = { url: String(request.url || '') }
  if (request.format) source.format = request.format
  if (request.color === 'daq') source.requestColor = 'daq'
  return source
}

/** One-letter codes of the standard residues; anything else reads as X. */
const ONE_LETTER = {
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I',
  LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
  MSE: 'M', SEC: 'U', PYL: 'O',
}

export function oneLetter(name) {
  return ONE_LETTER[String(name || '').toUpperCase()] || 'X'
}

/** At most this many picked residues are reported. */
const PICK_LIMIT = 200

export function createController(plugin, lib, { onError } = {}) {
  const { StateTransforms, PluginConfig } = lib.plugin
  const { Volume } = lib.volume
  const { Structure, StructureElement, StructureProperties } = lib.structure
  const ZoneTransform = zoneTransformer(lib)
  const VolumeRepresentation = StateTransforms.Representation.VolumeRepresentation3D

  const layers = new Map()
  const listeners = new Set()
  const subscriptions = []
  let snapshot = { layers: [], activity: null, controls: false, slab: 100, picked: { focus: null, selection: { count: 0, residues: [] } } }
  let activity = null
  let picked = snapshot.picked
  let queue = Promise.resolve()
  let disposed = false
  let zoneSerial = 0
  // While the controller changes cell states itself, Mol*'s change events are not read back.
  let muted = 0

  const report = (err) => (onError ? onError(err) : console.error(err))

  // ------------------------------------------------------------- snapshot
  function publicView(layer) {
    const { refs, updating, dirty, applied, removing, opacityChosen, zoneToken, ...rest } = layer
    return { ...rest }
  }

  /** The share of the scene's depth drawn, in percent. Mol*'s clipping counts the other way: 0 clips nothing. */
  function currentSlab() {
    const clipping = plugin.canvas3d?.props?.cameraClipping?.radius
    return Number.isFinite(clipping) ? clamp(100 - clipping, 1, 100) : 100
  }

  function emit() {
    if (disposed) return
    snapshot = {
      layers: [...layers.values()].map(publicView),
      activity,
      controls: Boolean(plugin.layout?.state?.showControls),
      slab: currentSlab(),
      picked,
    }
    listeners.forEach((listener) => listener())
  }

  function setActivity(text) {
    activity = text
    emit()
  }

  // ---------------------------------------------------------------- state
  const data = () => plugin.state.data
  const cell = (ref) => (ref ? data().cells.get(ref) : undefined)

  function enqueue(task) {
    const result = queue.then(() => (disposed ? null : task()))
    queue = result.catch(() => {})
    return result
  }

  function releaseZone(layer) {
    if (layer.zoneToken) zoneVolumes.delete(layer.zoneToken)
    layer.zoneToken = ''
  }

  async function deleteRefs(layer) {
    layer.removing = true
    releaseZone(layer)
    const root = layer.refs?.root
    if (root && cell(root)) await plugin.build().delete(root).commit()
  }

  // A layer that replaces another loads beside it: the old one stays drawn until
  // the new one is ready, so a reload that fails (file moved, server error) keeps it.
  async function retireReplaced(previous) {
    if (previous) await deleteRefs(previous).catch((err) => console.error('Mol* could not remove a replaced layer', err))
  }

  /** Undoes a load that failed: its own cells go, and the layer it was replacing comes back. */
  async function abandonLoad(key, layer, previous) {
    if (layers.get(key) === layer) {
      if (previous) layers.set(key, previous)
      else layers.delete(key)
    }
    await deleteRefs(layer).catch(() => {})
  }

  function reprRefs(layer) {
    if (layer.kind === 'volume') return [layer.refs.repr, layer.refs.outer].filter(Boolean)
    return [...Object.values(layer.refs.polymerByType || {}), ...Object.values(layer.refs.partReprs || {})]
  }

  /** Hides or shows cells without reading the change back as an edit made in Mol*. */
  function setHidden(refs, hidden) {
    muted += 1
    try {
      for (const ref of refs) if (cell(ref)) data().updateCellState(ref, { isHidden: hidden })
    } finally {
      muted -= 1
    }
  }

  function hasStructure() {
    return [...layers.values()].some((layer) => layer.kind === 'structure')
  }

  function nextMapColor() {
    const used = new Set([...layers.values()].filter((layer) => layer.kind === 'volume').map((layer) => layer.color))
    return (MAP_COLORS.find((color) => !used.has(color.value)) || MAP_NEUTRAL).value
  }

  function daqColors(request) {
    const given = request?.daqColors || {}
    return {
      low: parseColor(given.low) ?? parseColor('--daq-neg') ?? DAQ_FALLBACK.low,
      mid: parseColor(given.mid) ?? parseColor('--daq-model-mid') ?? DAQ_FALLBACK.mid,
      high: parseColor(given.high) ?? parseColor('--daq-pos') ?? DAQ_FALLBACK.high,
    }
  }

  function polymerColorTheme(layer) {
    if (layer.colorMode === 'daq') {
      const { low, mid, high } = layer.daqColors
      // The uncertainty theme reverses its list, so high comes first to put low scores in red.
      return { name: 'uncertainty', params: { domain: [...layer.daqDomain], list: { kind: 'interpolate', colors: [high, mid, low] } } }
    }
    if (layer.colorMode === 'bfactor') {
      // The DAQ colours the other way round: low B-factors (well ordered) blue, high ones red.
      const { low, mid, high } = layer.daqColors
      return { name: 'uncertainty', params: { domain: [...layer.bDomain], list: { kind: 'interpolate', colors: [low, mid, high] } } }
    }
    return { name: COLOR_THEMES[layer.colorMode] || 'chain-id', params: {} }
  }

  // ------------------------------------------------------------- volumes
  function recommendedSigma(volume) {
    try {
      const iso = volume._propertyData?.recommended_iso_value
      if (!iso) return null
      const value = iso.kind === 'relative' ? iso : Volume.adjustedIsoValue(volume, iso.absoluteValue, 'absolute')
      const relative = Volume.IsoValue.toRelative(value, volume.grid.stats).relativeValue
      return Number.isFinite(relative) ? round(relative, 2) : null
    } catch {
      return null
    }
  }

  /** The level that encloses about 1% of the voxels, in σ above the mean. */
  function automaticSigma(volume) {
    const { stats, cells } = volume.grid
    const values = cells?.data
    if (!values?.length || !stats.sigma) return 1.5
    const step = Math.max(1, Math.floor(values.length / 200000))
    const sample = new Float32Array(Math.ceil(values.length / step))
    let count = 0
    for (let index = 0; index < values.length; index += step) sample[count++] = values[index]
    const sorted = sample.subarray(0, count).sort()
    let level = sorted[Math.min(count - 1, Math.floor(count * 0.99))]
    // Masks and other near-binary maps: put the surface halfway to the top.
    if (level >= stats.max - Math.abs(stats.max) * 1e-6) level = (stats.mean + stats.max) / 2
    return round(clamp((level - stats.mean) / stats.sigma, -50, 50), 1)
  }

  function sigmaRange(stats, sigma) {
    if (!stats.sigma) return [0, 10]
    const low = (stats.min - stats.mean) / stats.sigma
    const high = (stats.max - stats.mean) / stats.sigma
    const start = high > 1.5 ? 0 : Math.floor(low * 10) / 10
    const end = Math.max(Math.ceil(Math.min(high, 20) * 10) / 10, start + 0.5)
    return [Math.min(start, sigma), Math.max(end, sigma)]
  }

  /** A level in σ of the previous map, carried over in absolute density to a map with other statistics. */
  function carrySigma(previous, sigma, stats) {
    if (!previous?.stats || !Number.isFinite(sigma)) return sigma
    if (!(stats.sigma > 0)) return sigma
    return round((previous.stats.mean + sigma * previous.stats.sigma - stats.mean) / stats.sigma, 2)
  }

  function volumeParams(layer, volume, sigma, alpha) {
    const { registry, themes } = plugin.representation.volume
    const provider = registry.get('isosurface')
    const colorProvider = themes.colorThemeRegistry.get('uniform')
    const sizeProvider = themes.sizeThemeRegistry.get(provider.defaultSizeTheme.name)
    return {
      type: {
        name: 'isosurface',
        params: {
          ...defaultValues(provider.getParams(themes, volume)),
          isoValue: Volume.IsoValue.relative(sigma),
          alpha,
          visuals: [MAP_STYLES[layer.style] || MAP_STYLES.surface],
        },
      },
      colorTheme: { name: 'uniform', params: { ...defaultValues(colorProvider.getParams({ volume })), value: layer.color } },
      sizeTheme: {
        name: sizeProvider.name,
        params: { ...defaultValues(sizeProvider.getParams({ volume })), ...(provider.defaultSizeTheme.props || {}) },
      },
    }
  }

  function volumeTarget(layer) {
    return { sigma: layer.sigma, opacity: layer.opacity, color: layer.color, style: layer.style, outer: layer.outer ? layer.outer.sigma : null }
  }

  async function addVolume(request) {
    const key = request.key || request.url
    const previous = layers.get(key)
    const label = fileName(request)
    const layer = {
      key,
      kind: 'volume',
      label,
      ...layerSource(request),
      status: 'loading',
      visible: true,
      color: parseColor(request.color) ?? previous?.color ?? nextMapColor(),
      sigma: Number.isFinite(request.sigma) ? request.sigma : null,
      opacity: Number.isFinite(request.opacity) ? clamp(request.opacity, 0.05, 1) : previous?.opacityChosen ? previous.opacity : hasStructure() ? 0.5 : 1,
      opacityChosen: Number.isFinite(request.opacity) || Boolean(previous?.opacityChosen),
      style: MAP_STYLES[request.style] ? request.style : MAP_STYLES[previous?.style] ? previous.style : 'surface',
      zone: previous?.zone ? { ...previous.zone } : { on: false, radius: ZONE_RADIUS.default },
      outer: null,
      stats: null,
      range: null,
      refs: {},
    }
    layers.set(key, layer)
    setActivity(`Opening ${label}`)
    try {
      const bytes = await readBytes(request.url)
      const raw = await plugin.builders.data.rawData({ data: bytes, label }, { state: { isGhost: true } })
      layer.refs.root = raw.ref
      const format = request.format || 'ccp4'
      const provider = plugin.dataFormats.get(format)
      if (!provider) throw new Error(`Mol* cannot read ${format} maps`)
      const parsed = await provider.parse(plugin, raw, request.entryId ? { entryId: request.entryId } : undefined)
      const selector = parsed.volume || parsed.volumes?.[0]
      const volume = selector?.cell?.obj?.data
      if (!volume?.grid) throw new Error('the file holds no readable map')
      const { min, max, mean, sigma } = volume.grid.stats
      layer.stats = { min, max, mean, sigma }
      if (layer.sigma === null) {
        // An absolute level (e.g. the contour DAQ used) beats the map's previous level, which beats a guess.
        // The previous level carries over in absolute density: a binned preview and the full map
        // have different statistics, so the same σ would draw a different surface.
        if (Number.isFinite(request.level) && sigma > 0) layer.sigma = round((request.level - mean) / sigma, 2)
        else if (previous?.stats && Number.isFinite(previous.sigma) && sigma > 0) layer.sigma = carrySigma(previous, previous.sigma, layer.stats)
        else if (Number.isFinite(previous?.sigma)) layer.sigma = previous.sigma
        else layer.sigma = recommendedSigma(volume) ?? automaticSigma(volume)
      }
      if (previous?.outer) layer.outer = { sigma: carrySigma(previous, previous.outer.sigma, layer.stats) }
      layer.range = sigmaRange(layer.stats, layer.sigma)
      if (layer.outer) layer.range = [Math.min(layer.range[0], layer.outer.sigma), layer.range[1]]
      const zone = await plugin.build().to(selector).apply(ZoneTransform, { token: '' }).commit()
      layer.refs.volume = selector.ref
      layer.refs.zone = zone.ref
      const update = plugin.build()
      layer.refs.repr = update.to(zone.ref).apply(VolumeRepresentation, volumeParams(layer, volume, layer.sigma, layer.opacity)).ref
      if (layer.outer) {
        layer.refs.outer = update.to(zone.ref).apply(VolumeRepresentation, volumeParams(layer, volume, layer.outer.sigma, OUTER_OPACITY)).ref
      }
      await update.commit()
      layer.applied = volumeTarget(layer)
      layer.status = 'ready'
    } catch (err) {
      await abandonLoad(key, layer, previous)
      throw failure(`Could not open ${label}`, err)
    } finally {
      setActivity(null)
    }
    await retireReplaced(previous)
    if (layer.zone.on) await refreshZone(layer).catch(report)
    // Settings changed while the map loaded apply now.
    scheduleVolumeUpdate(layer)
    emit()
    return publicView(layer)
  }

  function scheduleVolumeUpdate(layer) {
    if (layer.status !== 'ready' || !layer.refs.repr) return
    if (layer.updating) {
      layer.dirty = true
      return
    }
    layer.updating = true
    const apply = async () => {
      do {
        layer.dirty = false
        const target = volumeTarget(layer)
        const applied = layer.applied || {}
        const surfaceChanged = ['color', 'style'].some((name) => target[name] !== applied[name])
        const mainChanged = surfaceChanged || target.sigma !== applied.sigma || target.opacity !== applied.opacity
        let outer = layer.refs.outer && cell(layer.refs.outer) ? layer.refs.outer : null
        const outerChanged = target.outer !== applied.outer || (target.outer !== null && surfaceChanged) || (target.outer !== null && !outer)
        if (!mainChanged && !outerChanged) break
        const volume = cell(layer.refs.volume)?.obj?.data
        if (!volume || !cell(layer.refs.repr)) break
        const update = plugin.build()
        if (mainChanged) update.to(layer.refs.repr).update(volumeParams(layer, volume, target.sigma, target.opacity))
        let added = null
        if (target.outer === null) {
          if (outer) update.delete(outer)
          outer = null
        } else if (!outer) {
          outer = added = update.to(layer.refs.zone).apply(VolumeRepresentation, volumeParams(layer, volume, target.outer, OUTER_OPACITY)).ref
        } else if (outerChanged) {
          update.to(outer).update(volumeParams(layer, volume, target.outer, OUTER_OPACITY))
        }
        await update.commit()
        layer.refs.outer = outer
        layer.applied = target
        // A level added to a hidden map stays hidden with it.
        if (added && !layer.visible) setHidden([added], true)
      } while (layer.dirty && layers.get(layer.key) === layer)
    }
    apply()
      .catch((err) => console.error('Mol* volume update failed', err))
      .finally(() => {
        layer.updating = false
      })
  }

  /**
   * Restyle a map: {sigma?, opacity?, color?, style?, outer?: null|{sigma}, zone?: {on?, radius?}}.
   * Slider drags coalesce into one update at a time; a zone is cut again after each change.
   */
  function setVolume(key, patch) {
    const layer = layers.get(key)
    if (!layer || layer.kind !== 'volume') return
    const widen = (sigma) => {
      if (layer.range) layer.range = [Math.min(layer.range[0], sigma), Math.max(layer.range[1], sigma)]
    }
    if (Number.isFinite(patch.sigma)) {
      layer.sigma = round(patch.sigma, 2)
      widen(layer.sigma)
    }
    if (Number.isFinite(patch.opacity)) {
      layer.opacity = round(clamp(patch.opacity, 0.05, 1), 2)
      layer.opacityChosen = true
    }
    const color = parseColor(patch.color)
    if (color !== null) layer.color = color
    if (MAP_STYLES[patch.style]) layer.style = patch.style
    if (patch.outer === null) layer.outer = null
    else if (Number.isFinite(patch.outer?.sigma)) {
      layer.outer = { sigma: round(patch.outer.sigma, 2) }
      widen(layer.outer.sigma)
    }
    let zoneChanged = false
    if (patch.zone) {
      const zone = {
        on: patch.zone.on ?? layer.zone.on,
        radius: Number.isFinite(patch.zone.radius) ? round(clamp(patch.zone.radius, ZONE_RADIUS.min, ZONE_RADIUS.max), 1) : layer.zone.radius,
      }
      zoneChanged = zone.on !== layer.zone.on || (zone.on && zone.radius !== layer.zone.radius)
      layer.zone = zone
    }
    emit()
    scheduleVolumeUpdate(layer)
    if (zoneChanged) return enqueue(() => refreshZone(layer))
    return undefined
  }

  /** x, y, z of every atom drawn by the visible models, in their shown chains. */
  function modelAtoms() {
    const parts = []
    let total = 0
    const position = [0, 0, 0]
    for (const layer of layers.values()) {
      if (layer.kind !== 'structure' || layer.status !== 'ready' || !layer.visible) continue
      const structure = cell(layer.refs.filtered)?.obj?.data
      if (!structure?.units) continue
      const coords = new Float32Array(structure.elementCount * 3)
      let count = 0
      for (const unit of structure.units) {
        const { elements } = unit
        for (let index = 0; index < elements.length; index++) {
          unit.conformation.position(elements[index], position)
          coords[count++] = position[0]
          coords[count++] = position[1]
          coords[count++] = position[2]
        }
      }
      parts.push(coords.subarray(0, count))
      total += count
    }
    const atoms = new Float32Array(total)
    let offset = 0
    for (const part of parts) {
      atoms.set(part, offset)
      offset += part.length
    }
    return atoms
  }

  /** Cuts the map to the zone around the visible models, or restores the whole map. */
  async function refreshZone(layer) {
    if (layers.get(layer.key) !== layer || layer.status !== 'ready' || !cell(layer.refs.zone)) return
    const previous = layer.zoneToken || ''
    let token = ''
    if (layer.zone.on) {
      const volume = cell(layer.refs.volume)?.obj?.data
      const atoms = modelAtoms()
      if (volume && atoms.length) {
        token = `zone-${++zoneSerial}`
        zoneVolumes.set(token, zonedVolume(volume, atoms, layer.zone.radius))
      }
    }
    if (token === previous) return
    layer.zoneToken = token
    try {
      await plugin.build().to(layer.refs.zone).update({ token }).commit()
    } finally {
      if (previous) zoneVolumes.delete(previous)
    }
  }

  /** Cuts every zoned map again: run after the visible models or their chains change. */
  async function refreshZones() {
    for (const layer of [...layers.values()]) {
      if (layer.kind === 'volume' && layer.zone?.on) await refreshZone(layer).catch(report)
    }
  }

  // ----------------------------------------------------------- structures
  /** Chain IDs, the B-factor range, and whether pLDDT colouring applies, read once when a model loads. */
  function modelFacts(structure) {
    const chains = []
    const seen = new Set()
    let low = Infinity
    let high = -Infinity
    const location = StructureElement.Location.create(structure)
    for (const unit of structure.units) {
      const { elements } = unit
      location.unit = unit
      for (let index = 0; index < elements.length; index++) {
        location.element = elements[index]
        if (index === 0) {
          const id = StructureProperties.chain.auth_asym_id(location)
          if (!seen.has(id)) {
            seen.add(id)
            chains.push(id)
          }
        }
        const b = StructureProperties.atom.B_iso_or_equiv(location)
        if (b < low) low = b
        if (b > high) high = b
      }
    }
    let plddt = false
    try {
      const provider = plugin.representation.structure.themes.colorThemeRegistry.get(COLOR_THEMES.plddt)
      plddt = provider?.name === COLOR_THEMES.plddt && Boolean(provider.isApplicable({ structure }))
    } catch {
      plddt = false
    }
    const bDomain = Number.isFinite(low) && high - low > 1e-3 ? [round(low, 1), round(high, 1)] : null
    // Mol* takes the B-factors of any model not marked experimental as pLDDT, which is most files,
    // so pLDDT is offered as a choice only where the values could be pLDDT at all.
    plddt = plddt && Boolean(bDomain) && bDomain[0] >= 0 && bDomain[1] <= 100
    chains.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
    return { chains, bDomain, plddt }
  }

  function colorModes(daq, facts) {
    const scores = daq ? ['daq'] : [...(facts.bDomain ? ['bfactor'] : []), ...(facts.plddt ? ['plddt'] : [])]
    const modes = new Set(['chain', ...scores, 'entity', 'secondary', 'rainbow', 'residue', 'hydrophobicity', 'element'])
    return MODEL_COLOR_OPTIONS.map((option) => option.value).filter((value) => modes.has(value))
  }

  /** The IDs of the chains shown, or null when all are. */
  function shownChains(layer) {
    return layer.chains.every((chain) => chain.visible) ? null : layer.chains.filter((chain) => chain.visible).map((chain) => chain.id)
  }

  function chainBundle(structure, ids) {
    const loci = ids ? StructureElement.Schema.toLoci(structure, { items: ids.map((id) => ({ auth_asym_id: id })) }) : Structure.toStructureElementLoci(structure)
    return StructureElement.Bundle.fromLoci(loci)
  }

  async function addStructure(request) {
    const key = request.key || request.url
    const previous = layers.get(key)
    const label = fileName(request)
    const daq = request.color === 'daq'
    const layer = {
      key,
      kind: 'structure',
      label,
      ...layerSource(request),
      status: 'loading',
      visible: true,
      daq,
      colorMode: daq ? 'daq' : 'chain',
      colorModes: ['chain'],
      style: MODEL_STYLES[request.style] ? request.style : MODEL_STYLES[previous?.style] ? previous.style : 'cartoon',
      parts: { ...DEFAULT_PARTS, ...(previous?.parts || {}) },
      chains: [],
      partGroups: [],
      bDomain: null,
      daqDomain: Array.isArray(request.daqDomain) && request.daqDomain.length === 2 ? [...request.daqDomain] : [...DAQ_DOMAIN],
      daqColors: daqColors(request),
      refs: {},
    }
    layers.set(key, layer)
    setActivity(`Opening ${label}`)
    try {
      const bytes = await readBytes(request.url)
      const binary = /\.bcif\b/.test(nameHints(request)) || (bytes.length > 0 && bytes[0] >= 0x80)
      const payload = binary ? bytes : new TextDecoder().decode(bytes)
      const format = structureFormat(request, payload)
      const raw = await plugin.builders.data.rawData({ data: payload, label }, { state: { isGhost: true } })
      layer.refs.root = raw.ref
      const builder = plugin.builders.structure
      const trajectory = await builder.parseTrajectory(raw, format)
      const model = await builder.createModel(trajectory)
      const modelProperties = await builder.insertModelProperties(model)
      const structure = await builder.createStructure(modelProperties || model)
      const structureProperties = await builder.insertStructureProperties(structure)
      const target = structureProperties || structure
      const whole = target.cell?.obj?.data
      if (!whole?.units) throw new Error('the file holds no model Mol* can read')
      layer.refs.structure = target.ref

      const facts = modelFacts(whole)
      layer.bDomain = facts.bDomain
      layer.colorModes = colorModes(daq, facts)
      // A replaced model keeps its colouring unless the request names one.
      if (!request.color && previous && layer.colorModes.includes(previous.colorMode)) layer.colorMode = previous.colorMode
      const hidden = new Set((previous?.chains || []).filter((chain) => !chain.visible).map((chain) => chain.id))
      layer.chains = facts.chains.map((id) => ({ id, visible: !hidden.has(id) }))
      if (!layer.chains.some((chain) => chain.visible)) layer.chains = layer.chains.map((chain) => ({ ...chain, visible: true }))

      // Every part of the model hangs off one selection, so hiding a chain is one update. The parts
      // are found with every chain shown (Mol* drops an empty part), and the chains hidden in a
      // replaced model are hidden after.
      const filtered = await plugin
        .build()
        .to(target)
        .apply(StateTransforms.Model.StructureSelectionFromBundle, { bundle: chainBundle(whole, null), label: 'Shown chains' })
        .commit()
      layer.refs.filtered = filtered.ref
      const polymer = await builder.tryCreateComponentStatic(filtered, 'polymer')
      const parts = []
      for (const part of STRUCTURE_PARTS) {
        const component = await builder.tryCreateComponentStatic(filtered, part.component)
        if (component) parts.push({ part, ref: component.ref })
      }
      if (!polymer && !parts.length) throw new Error('the file holds no atoms Mol* can draw')
      layer.refs.polymerComponent = polymer?.ref
      layer.refs.parts = parts
      layer.partGroups = Object.keys(DEFAULT_PARTS).filter((group) => parts.some(({ part }) => part.group === group))
      layer.refs.polymerByType = {}
      layer.refs.partReprs = {}
      const update = plugin.build()
      if (polymer) for (const type of MODEL_STYLES[layer.style]) layer.refs.polymerByType[type] = buildPolymer(update, layer, type)
      for (const { part, ref } of parts) {
        if (layer.parts[part.group]) layer.refs.partReprs[part.component] = buildPart(update, part, ref)
      }
      await update.commit()
      const shown = shownChains(layer)
      if (shown) await plugin.build().to(filtered).update({ bundle: chainBundle(whole, shown), label: 'Shown chains' }).commit()
      layer.status = 'ready'
    } catch (err) {
      await abandonLoad(key, layer, previous)
      throw failure(`Could not open ${label}`, err)
    } finally {
      setActivity(null)
    }
    await retireReplaced(previous)
    // A map shown on its own is opaque; once a model joins it, make it see-through
    // unless the user already chose an opacity.
    for (const other of layers.values()) {
      if (other.kind === 'volume' && !other.opacityChosen && other.opacity === 1) {
        other.opacity = 0.5
        scheduleVolumeUpdate(other)
      }
    }
    emit()
    await refreshZones()
    return publicView(layer)
  }

  /** Adds one polymer representation (a Mol* type such as 'cartoon') to `update` and returns its ref. */
  function buildPolymer(update, layer, type) {
    const theme = polymerColorTheme(layer)
    const props = { type, color: theme.name, colorParams: theme.params }
    return plugin.builders.structure.representation.buildRepresentation(update, layer.refs.polymerComponent, props, {
      tag: `cryopilot-polymer-${type}`,
    }).ref
  }

  function buildPart(update, part, componentRef) {
    const props = { type: part.type }
    if (part.type === 'ball-and-stick') props.color = 'element-symbol'
    return plugin.builders.structure.representation.buildRepresentation(update, componentRef, props, { tag: `cryopilot-${part.component}` }).ref
  }

  /**
   * Draws the polymer as cartoon, sticks, or both; ligands keep their sticks. A hidden model
   * takes the new style when it is shown again: Mol* moves the camera when representations
   * change in a scene with nothing visible.
   */
  async function setStructureStyle(key, style) {
    const layer = layers.get(key)
    if (!layer || layer.kind !== 'structure' || layer.style === style || !MODEL_STYLES[style]) return
    layer.style = style
    emit()
    if (layer.visible) await applyStyle(layer)
  }

  /** Brings the layer's polymer representations in line with its style, keeping those that stay. */
  async function applyStyle(layer) {
    if (layer.status !== 'ready' || !cell(layer.refs.polymerComponent)) return
    const wanted = MODEL_STYLES[layer.style]
    if (Object.keys(layer.refs.polymerByType || {}).sort().join() === [...wanted].sort().join()) return
    const byType = { ...(layer.refs.polymerByType || {}) }
    const update = plugin.build()
    for (const [type, ref] of Object.entries(byType)) {
      if (wanted.includes(type)) continue
      if (cell(ref)) update.delete(ref)
      delete byType[type]
    }
    for (const type of wanted) if (!byType[type]) byType[type] = buildPolymer(update, layer, type)
    await update.commit()
    layer.refs.polymerByType = byType
  }

  /** Shows or hides ligands and waters: {ligands?, waters?}. A hidden model takes the change when shown. */
  async function setParts(key, patch) {
    const layer = layers.get(key)
    if (!layer || layer.kind !== 'structure') return
    const parts = { ...layer.parts }
    for (const group of Object.keys(DEFAULT_PARTS)) if (typeof patch[group] === 'boolean') parts[group] = patch[group]
    layer.parts = parts
    emit()
    if (layer.visible) await applyParts(layer)
  }

  async function applyParts(layer) {
    if (layer.status !== 'ready') return
    const reprs = { ...(layer.refs.partReprs || {}) }
    const update = plugin.build()
    let changed = false
    for (const { part, ref } of layer.refs.parts || []) {
      const shown = Boolean(reprs[part.component])
      if (layer.parts[part.group] && !shown && cell(ref)) {
        reprs[part.component] = buildPart(update, part, ref)
        changed = true
      } else if (!layer.parts[part.group] && shown) {
        if (cell(reprs[part.component])) update.delete(reprs[part.component])
        delete reprs[part.component]
        changed = true
      }
    }
    if (!changed) return
    await update.commit()
    layer.refs.partReprs = reprs
  }

  async function setStructureColor(key, mode) {
    const layer = layers.get(key)
    if (!layer || layer.kind !== 'structure' || layer.colorMode === mode || !layer.colorModes.includes(mode)) return
    layer.colorMode = mode
    emit()
    if (layer.status !== 'ready') return
    const update = plugin.build()
    for (const ref of Object.values(layer.refs.polymerByType || {})) {
      const old = cell(ref)?.transform?.params
      if (old) update.to(ref).update({ ...old, colorTheme: polymerColorTheme(layer) })
    }
    await update.commit()
  }

  /** Shows only the chains in `ids` (all chains for null). At least one chain stays shown. */
  async function showChains(key, ids) {
    const layer = layers.get(key)
    if (!layer || layer.kind !== 'structure' || layer.status !== 'ready') return
    const wanted = ids ? new Set(ids) : null
    const chains = layer.chains.map((chain) => ({ ...chain, visible: wanted ? wanted.has(chain.id) : true }))
    if (!chains.some((chain) => chain.visible)) return
    if (chains.every((chain, index) => chain.visible === layer.chains[index].visible)) return
    layer.chains = chains
    emit()
    const structure = cell(layer.refs.structure)?.obj?.data
    if (!structure || !cell(layer.refs.filtered)) return
    await plugin
      .build()
      .to(layer.refs.filtered)
      .update({ bundle: chainBundle(structure, shownChains(layer)), label: 'Shown chains' })
      .commit()
    await refreshZones()
  }

  // ---------------------------------------------------------------- focus
  /**
   * Centres a residue ({resnum}), a range ({start, end}), or a whole chain (neither).
   */
  async function focus({ key, chain, resnum, icode, start, end }) {
    const layer =
      (key && layers.get(key)) || [...layers.values()].reverse().find((entry) => entry.kind === 'structure' && entry.status === 'ready')
    if (!layer || layer.kind !== 'structure' || layer.status !== 'ready') throw new Error('Open a model before focusing a residue.')
    const structure = cell(layer.refs.structure)?.obj?.data
    if (!structure) throw new Error(`${layer.label} is not loaded.`)
    const first = Number.isFinite(Number(resnum)) && resnum !== null && resnum !== undefined ? Number(resnum) : start
    const number = first === null || first === undefined ? null : Number(first)
    const last = end === null || end === undefined ? number : Number(end)
    const insertion = icode && String(icode).trim() ? { pdbx_PDB_ins_code: String(icode).trim() } : {}
    const where = number === null ? {} : last !== number ? { beg_auth_seq_id: number, end_auth_seq_id: last } : { auth_seq_id: number, ...insertion }
    const candidates = [
      { auth_asym_id: String(chain), ...where },
      { label_asym_id: String(chain), ...where },
    ]
    let loci = null
    for (const schema of candidates) {
      const found = StructureElement.Schema.toLoci(structure, schema)
      if (!StructureElement.Loci.isEmpty(found)) {
        loci = found
        break
      }
    }
    if (!loci) {
      const what = number === null ? `Chain ${chain}` : last !== number ? `Residues ${chain} ${number}-${last}` : `Residue ${chain} ${number}`
      throw new Error(`${what} ${number === null || last === number ? 'is' : 'are'} not in ${layer.label}.`)
    }
    // A residue in a hidden chain brings its chain back.
    const hiddenChain = layer.chains.find((entry) => entry.id === String(chain) && !entry.visible)
    if (hiddenChain) await showChains(layer.key, [...(shownChains(layer) || []), hiddenChain.id])
    if (!layer.visible) await setVisible(layer.key, true)
    plugin.managers.structure.focus.setFromLoci(loci)
    plugin.managers.camera.focusLoci(loci, { durationMs: 250, extraRadius: 4, minRadius: 8 })
  }

  // ----------------------------------------------------------- visibility
  async function setVisible(key, visible) {
    const layer = layers.get(key)
    if (!layer) return
    layer.visible = visible
    emit()
    if (!layer.refs.root || !cell(layer.refs.root)) return
    const cells = data().selectQ((q) => q.byRef(layer.refs.root).subtree())
    setHidden(
      cells.map((entry) => entry.transform.ref),
      !visible,
    )
    if (visible && layer.kind === 'structure') {
      await applyStyle(layer)
      await applyParts(layer)
    }
    if (layer.kind === 'structure') enqueue(refreshZones).catch(report)
  }

  // --------------------------------------------------------------- remove
  async function remove(key) {
    const layer = layers.get(key)
    if (!layer) return
    layers.delete(key)
    emit()
    await deleteRefs(layer)
    if (layer.kind === 'structure') await refreshZones()
  }

  async function clear() {
    layers.forEach((layer) => {
      layer.removing = true
      releaseZone(layer)
    })
    layers.clear()
    emit()
    plugin.managers.structure.focus.clear()
    await plugin.clear()
  }

  // ---------------------------------------------------------------- queue
  /**
   * Runs a viewer request after the ones before it. Requests (store.showInViewer):
   *   {kind:'volume', url, label, key?, sigma?, level?, color?, opacity?, style?:'surface'|'mesh', format?:'ccp4'|'dscif', entryId?}
   *     sigma is the level in σ above the mean; level is an absolute level used when sigma is absent.
   *   {kind:'structure', url, label, key?, format?:'pdb'|'mmcif', color?:'chain'|'daq', style?, daqDomain?, daqColors?}
   *     format defaults to the file name, then the text (mmCIF starts with data_); style defaults to the replaced layer's.
   *   {kind:'focus', key?, chain, resnum, icode?}   key defaults to the newest model
   *   {kind:'style', key, style}   style is a key of MODEL_STYLES
   *   {kind:'visible', key, visible} | {kind:'color', key, mode}
   *   {kind:'focus', key?, chain, start?, end?}   a range, or the whole chain without start
   *   {kind:'remove', key} | {kind:'clear'}
   * A request whose key is already shown replaces that layer once the new one loads; a replaced layer
   * keeps its settings (a map its colour, absolute level, style, and zone; a model its style, colouring, and chains).
   */
  function run(request) {
    return enqueue(() => {
      switch (request.kind) {
        case 'volume':
          return addVolume(request)
        case 'structure':
          return addStructure(request)
        case 'focus':
          return focus(request)
        case 'style':
          return setStructureStyle(request.key, request.style)
        case 'visible':
          return setVisible(request.key, request.visible !== false)
        case 'color':
          return setStructureColor(request.key, request.mode)
        case 'remove':
          return remove(request.key)
        case 'clear':
          return clear()
        default:
          throw new Error(`Unknown viewer request: ${request.kind}`)
      }
    })
  }

  // ----------------------------------------------------------------- drop
  /**
   * Files dropped on the canvas open through the same requests as the rest of the app, so
   * they become layers. Mol*'s own loader would draw them with no layer to hide or remove,
   * so it never gets them: other files, Mol* sessions included, are refused.
   */
  function openDropped(files) {
    const refused = []
    for (const file of files) {
      const request = dropRequest(file)
      if (!request) {
        refused.push(file.name)
        continue
      }
      const url = URL.createObjectURL(file)
      run({ ...request, url })
        .catch(report)
        .finally(() => URL.revokeObjectURL(url))
    }
    if (refused.length) report(failure(`Could not open ${refused.join(', ')}`, new Error(DROP_HINT)))
    return true
  }

  // ---------------------------------------------------------------- scene
  function resetCamera() {
    plugin.managers.camera.reset()
  }

  async function screenshot(name = 'cryopilot-view') {
    const helper = plugin.helpers?.viewportScreenshot
    if (!helper) throw new Error('The viewer is not ready.')
    await helper.download(`${name.replace(/[^\w.-]+/g, '_')}.png`)
  }

  /** The view as a PNG data URL, drawn at the canvas size. */
  async function capture() {
    const helper = plugin.helpers?.viewportScreenshot
    if (!helper) throw new Error('The viewer is not ready.')
    return helper.getImageDataUri()
  }

  /** The polymer residues of a model, per chain in file order: [{chain, residues: [{resnum, icode, code}]}]. */
  function chainSequences(key) {
    const layer = layers.get(key)
    const structure = layer?.status === 'ready' ? cell(layer.refs.structure)?.obj?.data : null
    if (!structure) return []
    const chains = new Map()
    const location = StructureElement.Location.create(structure)
    for (const unit of structure.units) {
      if (!unit.model.atomicHierarchy) continue
      location.unit = unit
      const seen = new Set()
      const { elements } = unit
      for (let index = 0; index < elements.length; index++) {
        location.element = elements[index]
        if (StructureProperties.entity.type(location) !== 'polymer') break
        const chain = StructureProperties.chain.auth_asym_id(location)
        const resnum = StructureProperties.residue.auth_seq_id(location)
        const icode = StructureProperties.residue.pdbx_PDB_ins_code(location) || ''
        const id = `${resnum}${icode}`
        if (seen.has(id)) continue
        seen.add(id)
        if (!chains.has(chain)) chains.set(chain, [])
        chains.get(chain).push({ resnum, icode, code: oneLetter(StructureProperties.atom.label_comp_id(location)) })
      }
    }
    return [...chains].map(([chain, residues]) => ({ chain, residues }))
  }

  /** The model layer a structure in a loci belongs to. */
  function layerOfStructure(structure) {
    const root = structure?.root
    for (const layer of layers.values()) {
      if (layer.kind !== 'structure' || layer.status !== 'ready') continue
      if (cell(layer.refs.structure)?.obj?.data?.root === root) return layer
    }
    return null
  }

  function lociResidues(loci, limit) {
    const residues = []
    const seen = new Set()
    let count = 0
    if (!loci || !StructureElement.Loci.is(loci) || StructureElement.Loci.isEmpty(loci)) return { count, residues }
    const layer = layerOfStructure(loci.structure)
    StructureElement.Loci.forEachLocation(loci, (location) => {
      const chain = StructureProperties.chain.auth_asym_id(location)
      const resnum = StructureProperties.residue.auth_seq_id(location)
      const icode = StructureProperties.residue.pdbx_PDB_ins_code(location) || ''
      const id = `${chain}:${resnum}${icode}`
      if (seen.has(id)) return
      seen.add(id)
      count += 1
      if (residues.length < limit) {
        residues.push({ key: layer?.key || '', chain, resnum, icode, resname: StructureProperties.atom.label_comp_id(location) })
      }
    })
    return { count, residues }
  }

  function readPicked() {
    const current = plugin.managers.structure.focus.current
    const focused = current?.loci ? lociResidues(current.loci, 1).residues[0] || null : null
    const residues = []
    let count = 0
    for (const entry of plugin.managers.structure.selection.entries.values()) {
      const found = lociResidues(entry.selection, PICK_LIMIT - residues.length)
      count += found.count
      residues.push(...found.residues)
    }
    const next = { focus: focused, selection: { count, residues } }
    if (JSON.stringify(next) !== JSON.stringify(picked)) {
      picked = next
      emit()
    }
  }

  function setBackground(color) {
    const value = parseColor(color)
    if (value === null || !plugin.canvas3d) return
    plugin.canvas3d.setProps({ renderer: { ...plugin.canvas3d.props.renderer, backgroundColor: value } })
  }

  /**
   * Draws only `percent` of the scene's depth around the camera's target; 100 draws all of it.
   * Mol* ties this to the camera, so focusing a residue or resetting the view changes it too.
   */
  function setSlab(percent) {
    if (!plugin.canvas3d || !Number.isFinite(percent)) return
    const radius = 100 - Math.round(clamp(percent, 1, 100))
    plugin.canvas3d.setProps({ cameraClipping: { ...plugin.canvas3d.props.cameraClipping, radius } })
    emit()
  }

  /** Mol*'s own panels and viewport buttons, for power users. */
  function setControls(shown) {
    plugin.layout.setProps({ showControls: Boolean(shown) })
    plugin.layout.events.updated.next(undefined)
  }

  function syncViewportFlags() {
    const shown = Boolean(plugin.layout?.state?.showControls)
    let changed = false
    for (const flag of VIEWPORT_FLAGS) {
      const item = PluginConfig.Viewport[flag]
      if (item && plugin.config.get(item) !== shown) {
        plugin.config.set(item, shown)
        changed = true
      }
    }
    // Ask Mol*'s viewport buttons to render again with the new flags.
    if (changed) plugin.layout.events.updated.next(undefined)
    if (snapshot.controls !== shown) emit()
  }

  /** Keeps layers in step with edits made through Mol*'s own controls. */
  function syncFromState() {
    if (muted) return
    let changed = false
    for (const layer of layers.values()) {
      if (layer.status !== 'ready' || layer.removing) continue
      if (layer.refs.root && !cell(layer.refs.root)) {
        layers.delete(layer.key)
        releaseZone(layer)
        changed = true
        continue
      }
      const refs = reprRefs(layer).filter((ref) => cell(ref))
      if (refs.length) {
        const visible = refs.some((ref) => !cell(ref).state.isHidden)
        if (visible !== layer.visible) {
          layer.visible = visible
          changed = true
        }
      }
      if (layer.kind === 'volume' && !layer.updating && layer.stats) {
        const params = cell(layer.refs.repr)?.transform?.params
        const iso = params?.type?.params?.isoValue
        if (!iso) continue
        const sigma = round(Volume.IsoValue.toRelative(iso, layer.stats).relativeValue, 2)
        const opacity = params.type.params.alpha
        const color = params.colorTheme?.name === 'uniform' ? params.colorTheme.params.value : layer.color
        const visuals = params.type.params.visuals || []
        const style = visuals.includes(MAP_STYLES.mesh) && !visuals.includes(MAP_STYLES.surface) ? 'mesh' : 'surface'
        if (sigma !== layer.sigma || opacity !== layer.opacity || color !== layer.color || style !== layer.style) {
          Object.assign(layer, { sigma, opacity, color, style })
          layer.applied = { ...layer.applied, sigma, opacity, color, style }
          if (layer.range) layer.range = [Math.min(layer.range[0], sigma), Math.max(layer.range[1], sigma)]
          changed = true
        }
      }
    }
    if (changed) emit()
  }

  if (plugin.layout?.events?.updated) subscriptions.push(plugin.layout.events.updated.subscribe(syncViewportFlags))
  subscriptions.push(data().events.changed.subscribe(syncFromState))
  subscriptions.push(data().events.cell.stateUpdated.subscribe(syncFromState))
  // Focusing, resetting the view, and Mol*'s own settings all move the slab.
  const slabMoved = () => {
    if (snapshot.slab !== currentSlab()) emit()
  }
  for (const source of [plugin.canvas3d?.camera?.stateChanged, plugin.events?.canvas3d?.settingsUpdated]) {
    if (source) subscriptions.push(source.subscribe(slabMoved))
  }
  if (plugin.layout?.events?.updated) syncViewportFlags()
  // What the user clicks (focus) and selects, for the panel state the agent reads.
  const pickedChanged = () => {
    try {
      readPicked()
    } catch (err) {
      console.error('Mol* could not read the picked residues', err)
    }
  }
  if (plugin.managers.structure?.focus?.behaviors?.current) subscriptions.push(plugin.managers.structure.focus.behaviors.current.subscribe(pickedChanged))
  if (plugin.managers.structure?.selection?.events?.changed) subscriptions.push(plugin.managers.structure.selection.events.changed.subscribe(pickedChanged))
  plugin.managers.dragAndDrop?.addHandler(DROP_HANDLER, openDropped)
  emit()

  return {
    subscribe(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    getSnapshot: () => snapshot,
    run,
    setVolume,
    setVisible,
    setStructureColor,
    setStructureStyle: (key, style) => run({ kind: 'style', key, style }),
    setParts: (key, patch) => enqueue(() => setParts(key, patch)),
    showChains: (key, ids) => enqueue(() => showChains(key, ids)),
    remove: (key) => run({ kind: 'remove', key }),
    clear: () => run({ kind: 'clear' }),
    resetCamera,
    screenshot,
    capture,
    chainSequences,
    setBackground,
    setSlab,
    setControls,
    dispose() {
      disposed = true
      layers.forEach(releaseZone)
      plugin.managers.dragAndDrop?.removeHandler(DROP_HANDLER)
      subscriptions.forEach((subscription) => subscription.unsubscribe())
      listeners.clear()
    },
  }
}
