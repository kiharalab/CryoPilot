// Names and colours for the stage keys and statuses of the workflow graph.
// The colours are the --stage-* tokens in styles.css, set for both themes.

export const STAGES = [
  { key: 'import', label: 'Import' },
  { key: 'motion_ctf', label: 'Motion and CTF' },
  { key: 'picking', label: 'Picking' },
  { key: 'particles', label: 'Particles' },
  { key: 'class2d', label: '2D classes' },
  { key: 'initial_model', label: 'Initial model' },
  { key: 'refine', label: 'Refinement' },
  { key: 'classify3d', label: '3D classes' },
  { key: 'postprocess', label: 'Sharpening and validation' },
  { key: 'utility', label: 'Utility' },
  { key: 'external', label: 'External' },
  { key: 'analysis', label: 'Agent code' },
]

const KNOWN = new Set(STAGES.map((stage) => stage.key))

export function stageColor(stage) {
  const key = KNOWN.has(stage) ? stage : 'utility'
  return `var(--stage-${key.replace('_', '-')})`
}

export function stageLabel(stage) {
  return STAGES.find((entry) => entry.key === stage)?.label || 'Other'
}

export const STATUS_LABELS = {
  building: 'Building',
  queued: 'Queued',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  killed: 'Killed',
  unknown: 'Unknown',
}

export function statusLabel(status) {
  return STATUS_LABELS[status] || STATUS_LABELS.unknown
}

export const SYSTEM_LABELS = { cryosparc: 'CryoSPARC', relion: 'RELION', code: 'Code' }

export const ORIGIN_TAGS = { relion: 'from RELION', agent: "agent's code" }
