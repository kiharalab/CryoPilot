// Where the modeling agent's files are, relative to the project's modeling workspace,
// which of them a step offers to open, and where a run_daq step wrote its scores.
// Pure functions without imports, so node tests can load them.

/**
 * The modeling agent's paths are relative to its root ("workspaces/<slug>/...")
 * or absolute inside it. Returns the path relative to the project's modeling
 * workspace, or null when the file lies outside it. With `relative`, a relative
 * path without that prefix is taken as relative to the workspace already: the
 * modeling agent since 0.6.0 works in its workspace and reports paths that way.
 */
export function workspaceRelative(path, workspace, { relative = false } = {}) {
  if (!path || !workspace) return null
  const marker = `${String(workspace).replace(/^\.?\/+|\/+$/g, '')}/`
  const clean = String(path).replace(/^\.\//, '')
  if (clean.startsWith(marker)) return clean.slice(marker.length) || null
  const index = clean.indexOf(`/${marker}`)
  if (index !== -1) return clean.slice(index + marker.length + 1) || null
  if (relative && !clean.startsWith('/') && !clean.startsWith('~') && !clean.split('/').includes('..')) return clean || null
  return null
}

/**
 * The workspace-relative path of a file in a modeling request's "Inputs:" list.
 * Since 0.6.0 the server writes them relative to the workspace; earlier sessions
 * start them with workspaces/<slug>/. Absolute paths count only inside the workspace.
 */
export function inputPath(path, workspace) {
  return workspaceRelative(path, workspace, { relative: true })
}

// ------------------------------------------------------------------ paths
const STRUCTURE_RE = /\.(pdb|ent|cif|mmcif)$/i
const VOLUME_RE = /\.(mrc|map|ccp4)$/i
const VIEWABLE_IN_TEXT = /[^\s"'(),[\]{}<>`]+?\.(?:pdb|ent|cif|mmcif|mrc|map|ccp4)(?![\w]|\.\w)/gi
const INPUT_KEYS = ['model_path', 'map_path', 'pdb_path', 'path', 'protein_fasta_path', 'original_scores_path', 'flipped_scores_path']
/** Tools whose inputs are worth opening in 3D when they wrote no model or map of their own. */
const VISUAL_TOOLS = new Set(['render_pdb', 'render_map_views', 'render_map_model'])
const READ_ONLY_TOOLS = new Set([
  'read_file',
  'grep',
  'view_image',
  'view',
  'map_info',
  'find_regions',
  'check_cryozeta_job',
  'wait_for_cryozeta',
  // The panel functions show their files themselves.
  'show_in_viewer',
  'show_daq',
  'show_sequence',
  'show_alignment',
  'panel_state',
  'daq_panel_scores',
  'viewer_snapshot',
  // Code, shell, and sub-agent steps: the function steps inside them offer their own files.
  'run_code',
  'sh',
  'rlm',
])

/** Steps of the 0.6.0 modeling agent run inside a code step and use workspace-relative paths. */
function pathOptions(step) {
  return { relative: Boolean(step.parentCallId) }
}

export function viewerKind(path) {
  if (STRUCTURE_RE.test(path)) return 'structure'
  if (VOLUME_RE.test(path)) return 'volume'
  return null
}

/** Models and maps a modeling step wrote (or, for render tools, looked at), workspace-relative. */
export function viewerTargets(step, workspace) {
  if (step.agent !== 'modeling' || READ_ONLY_TOOLS.has(step.name) || !workspace) return []
  const args = step.args && typeof step.args === 'object' ? step.args : {}
  const options = pathOptions(step)
  const inputs = new Set(
    INPUT_KEYS.map((key) => args[key])
      .filter((value) => typeof value === 'string')
      .map((value) => workspaceRelative(value, workspace, options) || value),
  )
  const found = []
  const add = (path) => {
    const rel = workspaceRelative(path, workspace, options)
    if (!rel || !viewerKind(rel) || found.includes(rel)) return
    found.push(rel)
  }
  const outputs = []
  if (typeof args.output_path === 'string') outputs.push(args.output_path)
  for (const match of String(step.result?.text || '').matchAll(VIEWABLE_IN_TEXT)) outputs.push(match[0])
  for (const path of outputs) {
    const rel = workspaceRelative(path, workspace, options)
    if (rel && !inputs.has(rel)) add(path)
  }
  if (!found.length && VISUAL_TOOLS.has(step.name)) {
    for (const key of ['model_path', 'pdb_path', 'map_path']) if (typeof args[key] === 'string') add(args[key])
  }
  return found.slice(0, 4)
}

/**
 * The DAQ score table a run_daq step wrote, relative to the modeling workspace
 * (the path the DAQ panel lists it under), or null when it lies outside it.
 * The result lists a scoreTable per candidate (and one at the top for a single
 * candidate); the one for the candidate the step asked for wins. A result cut
 * short is searched as text, and the output folder in the arguments or the
 * result is the last resort.
 */
export function daqTablePath(step, workspace) {
  const options = pathOptions(step)
  const args = step.args && typeof step.args === 'object' ? step.args : {}
  const wanted = Number(args.candidate_index) > 0 ? Number(args.candidate_index) : null
  const text = String(step.result?.text || '')
  const parsed = parseObject(text)
  const candidates = Array.isArray(parsed.candidates) ? parsed.candidates : []
  const chosen = (wanted && candidates.find((candidate) => Number(candidate?.candidate_index) === wanted)) || null
  for (const path of [chosen?.scoreTable, parsed.scoreTable, candidates[0]?.scoreTable]) {
    const rel = typeof path === 'string' ? workspaceRelative(path, workspace, options) : null
    if (rel) return rel
  }
  const match = /"scoreTable":\s*("(?:[^"\\]|\\.)*")/.exec(text)
  if (match) {
    try {
      const rel = workspaceRelative(JSON.parse(match[1]), workspace, options)
      if (rel) return rel
    } catch {
      // not a JSON string after all; use the output folder
    }
  }
  const outputDir = typeof args.output_dir === 'string' ? args.output_dir : typeof parsed.output_dir === 'string' ? parsed.output_dir : null
  const folder = outputDir ? workspaceRelative(outputDir.replace(/\/+$/, ''), workspace, options) : null
  if (!folder) return null
  return `${folder}/candidate_${String(wanted || 1).padStart(3, '0')}/daq_scores.csv`
}

function parseObject(text) {
  if (!text.trim().startsWith('{')) return {}
  try {
    const parsed = JSON.parse(text)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}
