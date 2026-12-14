import test from 'node:test'
import assert from 'node:assert/strict'
import { fileDestination, isAlignment, resolveFileLink } from './links.js'

const ROOTS = [
  { key: 'modeling', path: '/data/projects/fab/modeling' },
  { key: 'uploads', path: '/data/projects/fab/uploads' },
  { key: 'cryosparc:s1', path: '/data/cryosparc/P26' },
]
const OPTIONS = { origin: 'http://localhost:8788', roots: ROOTS, workspace: 'workspaces/fab' }

test('workspace-relative links open in the modeling folder', () => {
  assert.deepEqual(resolveFileLink('outputs/final_model.cif', OPTIONS), { root: 'modeling', path: 'outputs/final_model.cif' })
  assert.deepEqual(resolveFileLink('./maps/J30%20map.mrc', OPTIONS), { root: 'modeling', path: 'maps/J30 map.mrc' })
  assert.deepEqual(resolveFileLink('workspaces/fab/outputs/a.fasta', OPTIONS), { root: 'modeling', path: 'outputs/a.fasta' })
  assert.equal(resolveFileLink('../secret.txt', OPTIONS), null)
  // Without a modeling workspace a relative link means nothing.
  assert.equal(resolveFileLink('outputs/a.cif', { ...OPTIONS, workspace: null }), null)
})

test('absolute paths and file URLs resolve against the project roots', () => {
  assert.deepEqual(resolveFileLink('/data/projects/fab/uploads/seq.fasta', OPTIONS), { root: 'uploads', path: 'seq.fasta' })
  assert.deepEqual(resolveFileLink('file:///data/cryosparc/P26/J30/map.mrc', OPTIONS), { root: 'cryosparc:s1', path: 'J30/map.mrc' })
  assert.equal(resolveFileLink('/etc/passwd', OPTIONS), null)
  assert.equal(resolveFileLink('/data/projects/fab/uploads', OPTIONS), null)
})

test('server file URLs resolve; web pages do not', () => {
  assert.deepEqual(resolveFileLink('/api/projects/p1/files/raw?root=modeling&path=out%2Fm.cif', OPTIONS), { root: 'modeling', path: 'out/m.cif' })
  assert.deepEqual(resolveFileLink('http://localhost:8788/api/projects/p1/files/raw?root=uploads&path=a.a3m', OPTIONS), { root: 'uploads', path: 'a.a3m' })
  assert.equal(resolveFileLink('https://www.rcsb.org/structure/1ABC', OPTIONS), null)
  assert.equal(resolveFileLink('mailto:someone@example.org', OPTIONS), null)
  assert.equal(resolveFileLink('#section', OPTIONS), null)
})

test('files open where they are best seen', () => {
  assert.equal(fileDestination('model.cif'), 'viewer')
  assert.equal(fileDestination('map.MRC'), 'viewer')
  assert.equal(fileDestination('query.a3m'), 'msa')
  assert.equal(fileDestination('family.sto'), 'msa')
  assert.equal(fileDestination('target.fasta'), 'sequence')
  assert.equal(fileDestination('daq_scores.csv'), 'daq-or-preview')
  assert.equal(fileDestination('notes.md'), 'preview')
  assert.equal(isAlignment('x.stockholm'), true)
})
