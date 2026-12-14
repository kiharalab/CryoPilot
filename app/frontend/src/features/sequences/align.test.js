// Run with `npm test`: linking sequence positions to model residues.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { columnToPosition, conservation, linkSequence, mapSequenceToChain } from './align.js'

const residues = (text, first = 1, skip = []) => {
  const out = []
  let number = first
  for (const code of text) {
    while (skip.includes(number)) number += 1
    out.push({ resnum: number, icode: '', code })
    number += 1
  }
  return out
}

test('positions map to the model numbering, not the FASTA index', () => {
  const sequence = 'MKTAYIAKQRQISFVKSHFSRQ'
  const model = residues('AYIAKQRQISFVKSHF', 101) // starts at sequence position 3, numbered from 101
  const map = mapSequenceToChain(sequence, model)
  assert.equal(map.get(3).resnum, 101)
  assert.equal(map.get(18).resnum, 116)
  assert.equal(map.has(0), false)
})

test('a missing loop leaves its positions unlinked and the rest numbered right', () => {
  const sequence = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ'
  // Residues 10-14 (QRQIS) are missing from the model.
  const model = [...residues('MKTAYIAKQ', 1), ...residues('FVKSHFSRQLEERLGLIEVQ', 14)]
  const map = mapSequenceToChain(sequence, model)
  assert.equal(map.get(0).resnum, 1)
  assert.equal(map.get(13).resnum, 14)
  for (const position of [9, 10, 11, 12]) assert.equal(map.has(position), false)
})

test('the best chain wins, and a chain the file names wins over a longer match', () => {
  const heavy = 'EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG'
  const light = 'DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSG'
  const chains = [{ chain: 'L', residues: residues(light) }, { chain: 'H', residues: residues(heavy) }]
  assert.equal(linkSequence(heavy, chains).chain, 'H')
  assert.equal(linkSequence(light, chains).chain, 'L')
  assert.equal(linkSequence('WWWWWWWWWWWWWWW', chains), null)
  const copies = [{ chain: 'A', residues: residues(heavy) }, { chain: 'B', residues: residues(heavy.slice(0, 30)) }]
  assert.equal(linkSequence(heavy, copies, ['B']).chain, 'B')
})

test('alignment columns map to residue positions and conservation counts gaps against', () => {
  assert.equal(columnToPosition('--AB-C', 2), 0)
  assert.equal(columnToPosition('--AB-C', 5), 2)
  assert.equal(columnToPosition('--AB-C', 4), null)
  const scores = conservation([{ sequence: 'AA-' }, { sequence: 'AC-' }, { sequence: 'A-B' }, { sequence: 'AC-' }], 3)
  assert.deepEqual([...scores], [1, 0.5, 0.25])
})
