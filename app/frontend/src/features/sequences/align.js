// Linking sequences to a model in the viewer. A FASTA position is not a
// residue number, so positions are matched to the model's own residues by
// sequence: every 5-residue word of the model chain that occurs exactly once in
// the sequence ties those positions to those residues. Missing loops and other
// numbering simply leave positions unlinked. Pure functions, for node tests.

export const WORD = 5

/** Map from 0-based sequence position to a model residue {resnum, icode, code}. */
export function mapSequenceToChain(sequence, residues, word = WORD) {
  const text = String(sequence || '').toUpperCase()
  const mapped = new Map()
  if (!residues?.length || text.length < word) return mapped
  const places = new Map()
  for (let index = 0; index + word <= text.length; index += 1) {
    const key = text.slice(index, index + word)
    const list = places.get(key)
    if (list) list.push(index)
    else places.set(key, [index])
  }
  for (let start = 0; start + word <= residues.length; start += 1) {
    const run = residues.slice(start, start + word)
    // A word that spans a gap in the model's numbering is not a real stretch of chain.
    if (run.some((residue, offset) => offset && residue.resnum - run[offset - 1].resnum > 1)) continue
    const key = run.map((residue) => residue.code).join('')
    if (key.includes('X')) continue
    const found = places.get(key)
    if (found?.length !== 1) continue
    run.forEach((residue, offset) => mapped.set(found[0] + offset, residue))
  }
  return mapped
}

/**
 * The chain of the model that matches a sequence best: {chain, map, coverage}, or null when
 * none covers at least 10 residues. `preferred` (a chain id the file or the agent names) wins
 * when it matches at all.
 */
export function linkSequence(sequence, chains, preferred = []) {
  let best = null
  for (const entry of chains || []) {
    const map = mapSequenceToChain(sequence, entry.residues)
    if (map.size < Math.min(10, sequence.length)) continue
    const candidate = { chain: entry.chain, map, coverage: map.size / Math.max(1, sequence.length) }
    const named = preferred.includes(entry.chain)
    const bestNamed = best && preferred.includes(best.chain)
    if (!best || (named && !bestNamed) || (named === bestNamed && map.size > best.map.size)) best = candidate
  }
  return best
}

/** The 0-based residue position of an alignment column in its (gapped) row, or null on a gap. */
export function columnToPosition(row, column) {
  const text = String(row || '')
  if (column < 0 || column >= text.length || text[column] === '-') return null
  let position = 0
  for (let index = 0; index < column; index += 1) if (text[index] !== '-') position += 1
  return position
}

/** Per column: the share of rows (gaps count against) that hold the most common residue. */
export function conservation(rows, columns) {
  const out = new Float32Array(columns)
  if (!rows?.length) return out
  // Letter counts per column in one flat array: fast enough for 4,000 x 20,000 alignments.
  const counts = new Uint16Array(columns * 26)
  for (const row of rows) {
    const text = row.sequence
    const width = Math.min(columns, text.length)
    for (let column = 0; column < width; column += 1) {
      const code = (text.charCodeAt(column) | 32) - 97
      if (code >= 0 && code < 26) counts[column * 26 + code] += 1
    }
  }
  for (let column = 0; column < columns; column += 1) {
    let top = 0
    for (let code = 0; code < 26; code += 1) top = Math.max(top, counts[column * 26 + code])
    out[column] = top / rows.length
  }
  return out
}

/** Residue classes for colouring (Clustal-like groups). */
export const RESIDUE_CLASS = {
  A: 'hydrophobic', I: 'hydrophobic', L: 'hydrophobic', M: 'hydrophobic', F: 'hydrophobic', W: 'hydrophobic', V: 'hydrophobic', C: 'hydrophobic',
  K: 'positive', R: 'positive',
  D: 'negative', E: 'negative',
  S: 'polar', T: 'polar', N: 'polar', Q: 'polar',
  G: 'glycine', P: 'proline',
  H: 'aromatic', Y: 'aromatic',
}

export const CLASS_COLORS = {
  hydrophobic: '#5b8bd0',
  positive: '#d65a5a',
  negative: '#b25bc4',
  polar: '#3fa06a',
  glycine: '#d98c3a',
  proline: '#c2a52e',
  aromatic: '#2f9ea3',
}

export function residueColor(letter) {
  return CLASS_COLORS[RESIDUE_CLASS[String(letter || '').toUpperCase()]] || null
}
