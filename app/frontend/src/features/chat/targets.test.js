// Run with `npm test`: modeling step cards name what they acted on, with the
// 0.6.0 argument names and the names of sessions made before 0.6.0.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { stepTarget } from './targets.js'

const step = (name, args, text = null) => ({ agent: 'modeling', name, args, result: text === null ? null : { text } })

test('render_pdb names the model under its 0.6.0 and its old argument', () => {
  assert.equal(stepTarget(step('render_pdb', { model_path: 'fits/model.cif' })), 'model.cif')
  assert.equal(stepTarget(step('render_pdb', { pdb_path: 'workspaces/p/model.pdb' })), 'model.pdb')
})

test('edit_model names the file it wrote, from the result when the argument is absent', () => {
  assert.equal(stepTarget(step('edit_model', { model_path: 'm.pdb', output_path: 'm_edit.pdb', operations: [] })), 'm_edit.pdb')
  assert.equal(stepTarget(step('edit_model', { model_path: 'm.pdb', operations: [] }, '{"output_path": "outputs/m_edited.pdb"}')), 'm_edited.pdb')
  assert.equal(stepTarget(step('edit_model', { model_path: 'm.pdb', operations: [] })), '')
})

test('every 0.6.0 card reads an argument the function has', () => {
  const cases = [
    ['sh', { command: 'ls outputs\nls data' }, 'ls outputs'],
    ['view', { path: 'renders/front.png' }, 'front.png'],
    ['map_info', { map_path: 'data/a.mrc' }, 'a.mrc'],
    ['flip_map', { map_path: 'data/a.mrc' }, 'a.mrc'],
    ['render_map_views', { map_path: 'data/a.mrc', contour: 0.1 }, 'a.mrc'],
    ['submit_cryozeta', { map_path: 'data/a.mrc', protein_fasta_path: 'seq.fasta' }, 'a.mrc'],
    ['check_cryozeta_job', { job_id: 'j1' }, 'j1'],
    ['wait_for_cryozeta', { job_id: 'j1' }, 'j1'],
    ['download_cryozeta_result', { job_id: 'j1' }, 'j1'],
    ['search_pdb_homologs', { protein_fasta_path: 'data/seq.fasta' }, 'seq.fasta'],
    ['download_pdb_homolog', { entity_id: '7ABC_1' }, '7ABC_1'],
    ['align_model_to_map', { model_path: 'm.cif', map_path: 'a.mrc' }, 'm.cif'],
    ['compare_map_hands', { original_scores_path: 'a.csv', flipped_scores_path: 'b.csv' }, ''],
    ['run_daq', { model_path: 'm.cif', map_path: 'a.mrc' }, 'm.cif'],
    ['run_qscore', { model_path: 'm.cif', map_path: 'a.mrc' }, 'm.cif'],
    ['residue_support', { model_path: 'm.cif', map_path: 'a.mrc', contour: 0.1 }, 'm.cif'],
    ['validate_model_phenix', { model_path: 'm.cif', map_path: 'a.mrc' }, 'm.cif'],
    ['compare_daq_stages', { before_scores_path: 'a.csv', after_scores_path: 'b.csv' }, ''],
    ['find_regions', { support_csv: 's.csv', where: 'fraction_above_contour < 0.5' }, 'fraction_above_contour < 0.5'],
    ['trim_regions', { model_path: 'm.pdb', output_path: 't.pdb', regions: ['A:1-5', 'A:9', 'B:3-4', 'C:1'] }, 'A:1-5, A:9, B:3-4 and 1 more'],
    ['refine_phenix', { model_path: 'm.cif', map_path: 'a.mrc', resolution: 3.1 }, 'm.cif'],
    ['refine_rosetta', { model_path: 'm.cif', map_path: 'a.mrc', resolution: 3.1 }, 'm.cif'],
    ['render_map_model', { model_path: 'm.cif', map_path: 'a.mrc' }, 'm.cif'],
    ['rlm', { task: 'Compare the hands.\nUse DAQ.' }, 'Compare the hands.'],
  ]
  for (const [name, args, expected] of cases) assert.equal(stepTarget(step(name, args)), expected, name)
})
