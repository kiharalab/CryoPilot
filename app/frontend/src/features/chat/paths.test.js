// Run with `npm test`: input chips open files given in either form of the "Inputs:" list.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { daqTablePath, inputPath, workspaceRelative } from './paths.js'
import { splitInputs } from './transcriptModel.js'

const WORKSPACE = 'workspaces/p'

test('inputs written relative to the workspace (0.6.0) open in the viewer', () => {
  const { inputs } = splitInputs('Build it.\n\nInputs:\n- Density map: inputs/emd_1234.map (3.1 Å)\n- Model: ./models/start.pdb')
  assert.deepEqual(
    inputs.map((input) => inputPath(input.path, WORKSPACE)),
    ['inputs/emd_1234.map', 'models/start.pdb'],
  )
})

test('inputs written from the agent root (before 0.6.0) open as they did', () => {
  const { inputs } = splitInputs('Build it.\n\nInputs:\n- Density map: workspaces/p/data/a.mrc (3.1 Å)')
  assert.equal(inputPath(inputs[0].path, WORKSPACE), 'data/a.mrc')
  assert.equal(inputPath('workspaces/p/data/a.mrc', WORKSPACE), workspaceRelative('workspaces/p/data/a.mrc', WORKSPACE))
})

test('absolute input paths open only inside the workspace', () => {
  assert.equal(inputPath('/home/u/sandbox/workspaces/p/data/a.mrc', WORKSPACE), 'data/a.mrc')
  assert.equal(inputPath('/home/u/maps/a.mrc', WORKSPACE), null)
  assert.equal(inputPath('../other/a.mrc', WORKSPACE), null)
})

// ---------------------------------------------------------------- run_daq
const daqStep = (args, result, parentCallId = 'k1') => ({
  agent: 'modeling',
  name: 'run_daq',
  args,
  parentCallId,
  result: { text: typeof result === 'string' ? result : JSON.stringify(result) },
})

test('the DAQ button finds the score table of the candidate the step scored', () => {
  const result = {
    candidates: [
      { candidate_index: 1, scoreTable: 'outputs/daq/candidate_001/daq_scores.csv' },
      { candidate_index: 2, scoreTable: 'outputs/daq/candidate_002/daq_scores.csv' },
    ],
    output_dir: '/home/u/sandbox/workspaces/p/outputs/daq',
  }
  assert.equal(daqTablePath(daqStep({ model_path: 'm.cif', map_path: 'a.mrc' }, result), WORKSPACE), 'outputs/daq/candidate_001/daq_scores.csv')
  assert.equal(daqTablePath(daqStep({ model_path: 'm.cif', candidate_index: 2 }, result), WORKSPACE), 'outputs/daq/candidate_002/daq_scores.csv')
  const single = { scoreTable: 'scores/daq_scores.csv', candidates: [{ candidate_index: 1, scoreTable: 'scores/daq_scores.csv' }] }
  assert.equal(daqTablePath(daqStep({ model_path: 'm.cif' }, single), WORKSPACE), 'scores/daq_scores.csv')
})

test('a cut-short DAQ result is searched as text, then the output folder in the result', () => {
  assert.equal(
    daqTablePath(daqStep({}, '{"candidates": [{"candidate_index": 1, "scoreTable": "outputs/daq/candidate_001/daq_scores.csv", "summ'), WORKSPACE),
    'outputs/daq/candidate_001/daq_scores.csv',
  )
  assert.equal(daqTablePath(daqStep({}, { output_dir: 'outputs/daq3' }), WORKSPACE), 'outputs/daq3/candidate_001/daq_scores.csv')
  assert.equal(daqTablePath(daqStep({}, 'DAQ failed'), WORKSPACE), null)
})

test('a run_daq step from before 0.6.0 finds its table as it did', () => {
  const step = daqStep(
    { model_path: 'workspaces/p/m.pdb', output_dir: 'workspaces/p/outputs/daq' },
    { ok: true, scoreTable: '/root/workspaces/p/outputs/daq/candidate_001/daq_scores.csv' },
    null,
  )
  assert.equal(daqTablePath(step, WORKSPACE), 'outputs/daq/candidate_001/daq_scores.csv')
  assert.equal(daqTablePath({ ...step, result: { text: 'cut' } }, WORKSPACE), 'outputs/daq/candidate_001/daq_scores.csv')
  // Outside the workspace there is no table to open.
  assert.equal(daqTablePath({ ...step, args: { output_dir: '/elsewhere/daq' }, result: { text: 'cut' } }, WORKSPACE), null)
})
