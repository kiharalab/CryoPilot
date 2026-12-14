// What a modeling step card names after its verb: the model, map, job, or
// command it acted on. Reads the 0.6.0 argument names, the names sessions from
// before 0.6.0 used, and the result when the argument was left to its default.
// Pure functions, so node tests can load them.
import { basename } from '../../lib/format.js'

const base = (path) => (path ? basename(String(path)) : '')

export function firstLine(text, limit = 160) {
  const line = String(text || '')
    .split('\n')
    .map((entry) => entry.trim())
    .find(Boolean)
  return line ? line.slice(0, limit) : ''
}

/** "A:10-25, B:3" for trim_regions, shortened after three regions. */
function regionList(regions) {
  if (!Array.isArray(regions) || !regions.length) return ''
  const shown = regions.slice(0, 3).join(', ')
  return regions.length > 3 ? `${shown} and ${regions.length - 3} more` : shown
}

/** The step's result as an object, when its text is JSON. */
export function resultObject(step) {
  const text = step.result?.text
  if (typeof text !== 'string' || !text.trim().startsWith('{')) return {}
  try {
    const parsed = JSON.parse(text)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

// (args, result) -> the target text. `result` is {} until the step finishes.
const TARGETS = {
  run_daq: (a) => base(a.model_path),
  render_pdb: (a) => base(a.model_path || a.pdb_path),
  flip_map: (a) => base(a.map_path),
  align_model_to_map: (a) => base(a.model_path),
  search_pdb_homologs: (a) => base(a.protein_fasta_path),
  download_pdb_homolog: (a) => a.entity_id,
  run_qscore: (a) => base(a.model_path),
  render_map_views: (a) => base(a.map_path),
  render_map_model: (a) => base(a.model_path),
  residue_support: (a) => base(a.model_path),
  edit_model: (a, r) => base(a.output_path || r.output_path),
  trim_regions: (a) => regionList(a.regions),
  find_regions: (a) => a.where,
  map_info: (a) => base(a.map_path),
  validate_model_phenix: (a) => base(a.model_path),
  refine_phenix: (a) => base(a.model_path),
  refine_rosetta: (a) => base(a.model_path),
  submit_cryozeta: (a) => base(a.map_path),
  check_cryozeta_job: (a) => a.job_id,
  wait_for_cryozeta: (a) => a.job_id,
  download_cryozeta_result: (a) => a.job_id,
  read_file: (a) => base(a.path),
  write_file: (a) => base(a.path),
  bash: (a) => firstLine(a.command),
  grep: (a) => a.pattern,
  view_image: (a) => base(a.image_path || a.path),
  sh: (a) => firstLine(a.command),
  view: (a) => base(a.path),
  rlm: (a) => firstLine(typeof a.task === 'string' ? a.task : '', 120),
  show_in_viewer: (a) => [base(a.model_path), base(a.map_path)].filter(Boolean).join(' and '),
  show_daq: (a) => base(a.scores_path || a.model_path),
  show_sequence: (a) => base(a.path),
  show_alignment: (a) => base(a.path),
  daq_panel_scores: (a) => [a.chain, a.residues].filter(Boolean).join(' '),
}

/** The target text of a modeling step card, or '' when it names none. */
export function stepTarget(step) {
  const target = TARGETS[step.name]
  if (!target) return ''
  const args = step.args && typeof step.args === 'object' ? step.args : {}
  return String(target(args, resultObject(step)) || '')
}
