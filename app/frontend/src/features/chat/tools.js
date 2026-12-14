// How a tool step reads in the conversation: an icon, a short verb phrase,
// and its target (targets.js), for the reconstruction agent's REPL tools and
// the modeling agent's tools. Also opens a workspace file in the viewer.
import {
  Activity,
  Bot,
  Box,
  Camera,
  ChartColumn,
  CloudUpload,
  CodeXml,
  Dna,
  Eye,
  Crosshair,
  Download,
  FilePen,
  FileText,
  FlipHorizontal2,
  Gauge,
  Globe,
  Hourglass,
  Image,
  Info,
  Layers,
  ListFilter,
  ListChecks,
  RefreshCw,
  Rows3,
  Scale,
  ScanSearch,
  Scissors,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  SquareTerminal,
  Wrench,
} from 'lucide-react'
import { api } from '../../lib/api'
import { basename } from '../../lib/format'
import { useApp } from '../../store/app'
import { viewerRequestForFile } from '../files/fileTypes'
import { viewerKind } from './paths'
import { firstLine, stepTarget } from './targets'

const base = (path) => (path ? basename(String(path)) : '')


/** Reads the intent of a REPL cell: its leading comment, else a leading print, else its first line. */
export function summarizeCode(code) {
  const lines = String(code || '')
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
  const head = lines.slice(0, 3)
  const commentLine = head.find((line) => line.startsWith('#') && !line.startsWith('#!'))
  const comment = commentLine ? commentLine.replace(/^#+\s*/, '').trim() : ''
  let printed = ''
  for (const line of lines.slice(0, 5)) {
    const match = /^print\(\s*f?(['"])(.+?)\1/.exec(line)
    // Only plain sentences: skip f-string placeholders and code-like text.
    if (match && match[2].includes(' ') && match[2].length >= 12 && !/[{}()[\]=\\]/.test(match[2])) {
      printed = match[2].replace(/[\s:.-]+$/, '').trim()
      break
    }
  }
  return {
    comment: comment.length > 3 ? comment.slice(0, 220) : '',
    printed,
    firstLine: lines[0] ? lines[0].slice(0, 160) : '',
  }
}

function jobUids(text) {
  const found = new Set()
  for (const match of String(text || '').slice(0, 600).matchAll(/\bJ\d+\b/g)) found.add(match[0])
  return [...found]
}

// `text` describes a finished step; `runningText` the same step while it runs.
const MODELING_TOOLS = {
  run_daq: { icon: Activity, text: 'Scored with DAQ', runningText: 'Scoring with DAQ' },
  render_pdb: { icon: Box, text: 'Rendered', runningText: 'Rendering' },
  flip_map: { icon: FlipHorizontal2, text: 'Flipped the map hand', runningText: 'Flipping the map hand' },
  align_model_to_map: { icon: Crosshair, text: 'Fitted into the map', runningText: 'Fitting into the map' },
  search_pdb_homologs: {
    icon: Search,
    text: 'Searched the PDB for homologs',
    runningText: 'Searching the PDB for homologs',
  },
  download_pdb_homolog: { icon: Download, text: 'Downloaded homolog', runningText: 'Downloading homolog' },
  run_qscore: { icon: Gauge, text: 'Computed Q-scores', runningText: 'Computing Q-scores' },
  compare_map_hands: { icon: Scale, text: 'Compared map hands', runningText: 'Comparing map hands' },
  render_map_views: { icon: Layers, text: 'Rendered contour views', runningText: 'Rendering contour views' },
  render_map_model: { icon: ScanSearch, text: 'Rendered model in density', runningText: 'Rendering model in density' },
  residue_support: { icon: ListChecks, text: 'Checked residue support', runningText: 'Checking residue support' },
  edit_model: { icon: Scissors, text: 'Edited model', runningText: 'Editing model' },
  trim_regions: { icon: Scissors, text: 'Trimmed', runningText: 'Trimming' },
  find_regions: { icon: ListFilter, text: 'Found regions where', runningText: 'Finding regions where', mono: true },
  map_info: { icon: Info, text: 'Read map statistics', runningText: 'Reading map statistics' },
  compare_daq_stages: { icon: ChartColumn, text: 'Compared DAQ between versions', runningText: 'Comparing DAQ between versions' },
  validate_model_phenix: { icon: ShieldCheck, text: 'Validated with Phenix', runningText: 'Validating with Phenix' },
  refine_phenix: { icon: SlidersHorizontal, text: 'Refined with Phenix', runningText: 'Refining with Phenix' },
  refine_rosetta: { icon: SlidersHorizontal, text: 'Relaxed with Rosetta', runningText: 'Relaxing with Rosetta' },
  submit_cryozeta: { icon: CloudUpload, text: 'Submitted to CryoZeta', runningText: 'Submitting to CryoZeta' },
  check_cryozeta_job: { icon: RefreshCw, text: 'Checked CryoZeta job', runningText: 'Checking CryoZeta job' },
  wait_for_cryozeta: {
    icon: Hourglass,
    text: 'Waited for CryoZeta',
    runningText: 'Waiting for CryoZeta',
    hint: 'CryoZeta jobs take one to several hours. The agent checks the job every 30 minutes, or every 5 minutes when it runs on this computer.',
  },
  download_cryozeta_result: {
    icon: Download,
    text: 'Downloaded CryoZeta model',
    runningText: 'Downloading CryoZeta model',
  },
  read_file: { icon: FileText, text: 'Read', runningText: 'Reading' },
  write_file: { icon: FilePen, text: 'Wrote', runningText: 'Writing' },
  bash: { icon: SquareTerminal, text: 'Ran', runningText: 'Running', mono: true },
  grep: { icon: Search, text: 'Searched for', runningText: 'Searching for', mono: true },
  view_image: { icon: Image, text: 'Viewed', runningText: 'Viewing' },
  sh: { icon: SquareTerminal, text: 'Ran', runningText: 'Running', mono: true },
  view: { icon: Image, text: 'Viewed', runningText: 'Viewing' },
  rlm: { icon: Bot, text: 'Sub-agent', runningText: 'Sub-agent' },
  show_in_viewer: { icon: Box, text: 'Showed in the viewer', runningText: 'Showing in the viewer' },
  show_daq: { icon: Activity, text: 'Showed DAQ scores', runningText: 'Showing DAQ scores' },
  show_sequence: { icon: Dna, text: 'Showed the sequence', runningText: 'Showing the sequence' },
  show_alignment: { icon: Rows3, text: 'Showed the alignment', runningText: 'Showing the alignment' },
  panel_state: { icon: Eye, text: 'Read what the panels show', runningText: 'Reading what the panels show' },
  daq_panel_scores: { icon: Activity, text: 'Read DAQ scores from the panel', runningText: 'Reading DAQ scores from the panel' },
  viewer_snapshot: { icon: Camera, text: 'Took a picture of the viewer', runningText: 'Taking a picture of the viewer' },
}

function humanize(name) {
  const text = String(name || 'tool').replace(/_/g, ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

function firstStringArgument(args) {
  if (!args || typeof args !== 'object') return ''
  const value = Object.values(args).find((entry) => typeof entry === 'string' && entry.trim())
  return value ? firstLine(value, 120) : ''
}

/**
 * {icon, text, target, mono, hint} for a step. `text` is the verb phrase (or
 * the whole description for REPL cells), `target` the object it acted on.
 */
export function describeStep(step, { running = false } = {}) {
  const args = step.args && typeof step.args === 'object' ? step.args : {}
  // The modeling agent's code steps read like the reconstruction agent's.
  if (step.agent === 'reconstruction' || step.name === 'run_code') {
    if (step.name === 'run_code' || step.name === 'run_and_wait') {
      const waits = step.name === 'run_and_wait'
      const { comment, printed, firstLine: line } = summarizeCode(args.code)
      const jobs = waits ? jobUids(`${args.condition || ''}\n${args.code || ''}`) : []
      const described = comment || printed || (jobs.length ? `Waited for ${jobs.slice(0, 3).join(', ')}` : '')
      if (described) return { icon: waits ? Hourglass : CodeXml, text: described.charAt(0).toUpperCase() + described.slice(1) }
      const text = waits ? (running ? 'Running and waiting' : 'Ran and waited') : running ? 'Running Python' : 'Ran Python'
      return { icon: waits ? Hourglass : CodeXml, text, target: line, mono: true }
    }
    if (step.name === 'view_image') {
      return { icon: Image, text: running ? 'Viewing' : 'Viewed', target: base(args.image_path), mono: true }
    }
    if (step.name === 'web_search') {
      const papers = args.source === 'papers'
      const verb = papers ? (running ? 'Searching papers for' : 'Searched papers for') : running ? 'Searching the web for' : 'Searched the web for'
      return { icon: Search, text: verb, target: args.query || '' }
    }
    if (step.name === 'web_fetch') {
      return { icon: Globe, text: running ? 'Reading' : 'Read', target: args.url || '', mono: true }
    }
    return { icon: Wrench, text: humanize(step.name), target: firstStringArgument(args), mono: true }
  }
  const known = MODELING_TOOLS[step.name]
  if (!known) return { icon: Wrench, text: humanize(step.name), target: firstStringArgument(args), mono: true }
  const target = stepTarget(step)
  return {
    icon: known.icon,
    text: running && known.runningText ? known.runningText : known.text,
    target,
    // File names and commands read better in mono; job ids and phrases do not.
    mono: Boolean(known.mono || /\.\w{1,6}$/.test(target)),
    hint: running ? known.hint : undefined,
  }
}

/** Opens a model or map from the project's modeling workspace in Mol*, keyed like the Files tab keys it. */
export function showFileInViewer(projectId, rel) {
  if (!projectId || !viewerKind(rel)) return
  useApp.getState().showInViewer(viewerRequestForFile(api.fileUrl(projectId, 'modeling', rel), 'modeling', rel, basename(rel)))
}
