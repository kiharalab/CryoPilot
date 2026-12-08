// Run with `npm test` (node --test). No browser and no dependency.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { DROP_HINT, createController, dropRequest, gridToCartesian, zoneMask, zonedVolume } from './molstar.js'

const file = (name, size = 10, lastModified = 1) => ({ name, size, lastModified })

test('dropped maps and models become viewer requests keyed by the file', () => {
  for (const name of ['emd_1.mrc', 'EMD_1.MAP', 'half.ccp4', 'masked.mrc.gz']) {
    assert.equal(dropRequest(file(name)).kind, 'volume', name)
  }
  for (const name of ['1crn.cif', 'model.PDB', 'pdb1crn.ent', 'x.mmcif', 'x.bcif', 'x.cif.gz']) {
    assert.equal(dropRequest(file(name)).kind, 'structure', name)
  }
  assert.deepEqual(dropRequest(file('1crn.cif', 42, 7)), { kind: 'structure', key: 'drop:1crn.cif:42:7', label: '1crn.cif' })
  for (const name of ['session.molx', 'ligand.sdf', 'notes.txt', 'mrc', 'model.cif.bak']) {
    assert.equal(dropRequest(file(name)), null, name)
  }
})

function fakePlugin() {
  const handlers = new Map()
  const subject = { subscribe: () => ({ unsubscribe() {} }) }
  return {
    handlers,
    state: { data: { cells: new Map(), events: { changed: subject, cell: { stateUpdated: subject } } } },
    managers: {
      dragAndDrop: {
        addHandler: (name, handler) => handlers.set(name, handler),
        removeHandler: (name) => handlers.delete(name),
      },
    },
  }
}

class VolumeData {
  constructor(data, props) {
    this.data = data
    this.props = props
  }
}
const lib = {
  plugin: {
    StateTransforms: { Representation: {} },
    PluginConfig: {},
    PluginStateObject: { Volume: { Data: VolumeData } },
    PluginStateTransform: { BuiltIn: (definition) => (implementation) => ({ definition, ...implementation }) },
  },
  volume: { Volume: {} },
  structure: { Structure: {}, StructureElement: {}, StructureProperties: {} },
}

test('the controller takes every drop from Mol* and refuses what it cannot open', async () => {
  const plugin = fakePlugin()
  const errors = []
  const controller = createController(plugin, lib, { onError: (err) => errors.push(err) })
  const handler = [...plugin.handlers.values()][0]
  assert.equal(typeof handler, 'function')

  assert.equal(await handler([file('session.molx'), file('ligand.sdf')], plugin), true)
  assert.equal(errors.length, 1)
  assert.equal(errors[0].title, 'Could not open session.molx, ligand.sdf')
  assert.equal(errors[0].detail, DROP_HINT)
  assert.deepEqual(controller.getSnapshot().layers, [])

  controller.dispose()
  assert.equal(plugin.handlers.size, 0)
})

// A 5 x 4 x 3 grid with 2, 1.5 and 1 Å steps, its origin at (10, -3, 4), stored x fastest.
const dims = [5, 4, 3]
const matrix = [2, 0, 0, 0, 0, 1.5, 0, 0, 0, 0, 1, 0, 10, -3, 4, 1]
const offset = (i, j, k) => i + dims[0] * (j + dims[1] * k)
const size = dims[0] * dims[1] * dims[2]
const position = (i, j, k) => [10 + 2 * i, -3 + 1.5 * j, 4 + k]

function bruteForce(atoms, radius) {
  const mask = new Uint8Array(size)
  for (let k = 0; k < dims[2]; k++)
    for (let j = 0; j < dims[1]; j++)
      for (let i = 0; i < dims[0]; i++) {
        const p = position(i, j, k)
        for (let n = 0; n < atoms.length; n += 3) {
          if ((p[0] - atoms[n]) ** 2 + (p[1] - atoms[n + 1]) ** 2 + (p[2] - atoms[n + 2]) ** 2 <= radius * radius) mask[offset(i, j, k)] = 1
        }
      }
  return mask
}

test('the zone mask keeps exactly the voxels within the radius of an atom', () => {
  const cases = [
    [new Float32Array([14, -1.5, 5]), 2.1],
    [new Float32Array([14, -1.5, 5, 18.5, 2.9, 6.2]), 2.6],
    [new Float32Array([9, -4, 3]), 1.8], // outside the box, touching a corner
    [new Float32Array([100, 100, 100]), 3], // far away: nothing
  ]
  for (const [atoms, radius] of cases) {
    const mask = zoneMask({ dims, matrix, size, offset }, atoms, radius)
    assert.deepEqual([...mask], [...bruteForce(atoms, radius)], `${[...atoms]} r=${radius}`)
  }
  assert.equal(zoneMask({ dims, matrix, size, offset }, new Float32Array([14, -1.5, 5]), 0).some(Boolean), false)
})

test('the zone mask matches brute force on skewed grids and any storage order', () => {
  const skewed = [1.5, 0, 0, 0, 0.4, 1.2, 0, 0, -0.3, 0.2, 0.9, 0, -2, 5, 1, 1]
  const at = (g, i, j, k) => [0, 1, 2].map((r) => g[r] * i + g[4 + r] * j + g[8 + r] * k + g[12 + r])
  const orders = {
    xFastest: (i, j, k) => i + dims[0] * (j + dims[1] * k),
    zFastest: (i, j, k) => k + dims[2] * (j + dims[1] * i),
  }
  let seed = 7
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647)
  for (const g of [matrix, skewed]) {
    for (const [name, order] of Object.entries(orders)) {
      for (let trial = 0; trial < 40; trial++) {
        const atoms = new Float32Array(3 * (1 + Math.floor(random() * 4))).map((_, n) => at(g, 2, 1.5, 1)[n % 3] + (random() - 0.5) * 10)
        const radius = 0.3 + random() * 4
        const expected = new Uint8Array(size)
        for (let k = 0; k < dims[2]; k++)
          for (let j = 0; j < dims[1]; j++)
            for (let i = 0; i < dims[0]; i++) {
              const p = at(g, i, j, k)
              for (let n = 0; n < atoms.length; n += 3) {
                if ((p[0] - atoms[n]) ** 2 + (p[1] - atoms[n + 1]) ** 2 + (p[2] - atoms[n + 2]) ** 2 <= radius * radius) expected[order(i, j, k)] = 1
              }
            }
        const mask = zoneMask({ dims, matrix: g, size, offset: order }, atoms, radius)
        assert.deepEqual([...mask], [...expected], `${name} trial ${trial}`)
      }
    }
  }
})

test('a spacegroup grid maps indices like Mol*: cell, box origin, then step', () => {
  // An orthogonal 40 x 30 x 20 Å cell sampled 20 x 15 x 10, the box starting at index (4, 3, 2).
  const grid = {
    transform: {
      kind: 'spacegroup',
      cell: { fromFractional: [40, 0, 0, 0, 0, 30, 0, 0, 0, 0, 20, 0, 0, 0, 0, 1] },
      fractionalBox: { min: [4 / 20, 3 / 15, 2 / 10], max: [14 / 20, 9 / 15, 7 / 10] },
    },
    cells: { space: { dimensions: [10, 6, 5] } },
  }
  const m = gridToCartesian(grid)
  const at = (i, j, k) => [0, 1, 2].map((r) => m[r] * i + m[4 + r] * j + m[8 + r] * k + m[12 + r])
  const close = (a, b) => a.every((value, index) => Math.abs(value - b[index]) < 1e-9)
  assert.ok(close(at(0, 0, 0), [8, 6, 4]))
  assert.ok(close(at(1, 2, 3), [10, 10, 10]))
  assert.deepEqual(gridToCartesian({ transform: { kind: 'matrix', matrix }, cells: { space: { dimensions: dims } } }), matrix)
})

test('a zoned volume keeps the map statistics and floors everything outside the zone', () => {
  const values = new Float32Array(size).map((_, index) => index + 1)
  class Properties {}
  const volume = {
    label: 'map',
    customProperties: new Properties(),
    _propertyData: { texture: 'whole map' },
    grid: {
      transform: { kind: 'matrix', matrix },
      stats: { min: -7, max: size, mean: 3, sigma: 2 },
      cells: { space: { dimensions: dims, dataOffset: offset }, data: values },
    },
  }
  const zoned = zonedVolume(volume, new Float32Array([14, -1.5, 5]), 0.5)
  assert.equal(zoned.grid.stats, volume.grid.stats)
  assert.notEqual(zoned._propertyData, volume._propertyData)
  assert.ok(zoned.customProperties instanceof Properties)
  assert.notEqual(zoned.customProperties, volume.customProperties)
  assert.equal(values[offset(2, 1, 1)], offset(2, 1, 1) + 1)
  const kept = [...zoned.grid.cells.data].map((value, index) => (value === -7 ? null : index))
  assert.deepEqual(kept.filter((index) => index !== null), [offset(2, 1, 1)])
  assert.equal(zoned.grid.cells.data[offset(2, 1, 1)], values[offset(2, 1, 1)])
})
