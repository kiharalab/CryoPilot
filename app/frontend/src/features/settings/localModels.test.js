import assert from 'node:assert/strict'
import { test } from 'node:test'
import { localFamilies, localMatches, localPreset, localTag, modelLabel, selectedDevices } from './localModels.js'

test('discovery lists unique local tags and keeps exact custom and hosted names', () => {
  const tags = localFamilies.flatMap((family) => family.variants.map(([tag]) => tag))
  assert.equal(new Set(tags).size, tags.length)
  assert.ok(tags.every((tag) => tag.includes(':') && !tag.includes('cloud')))
  assert.equal(modelLabel('ollama/muse-glimmer-1.5:latest'), 'Muse Glimmer 1.5 · 30B')
  assert.equal(modelLabel('ollama/gemma4:e2b'), 'Gemma 4 · E2B')
  assert.equal(modelLabel('ollama/qwen4'), 'Qwen 4 · 35B A3B')
  assert.equal(modelLabel('ollama/lab/test:q8'), 'lab/test:q8')
  assert.equal(modelLabel('gpt-5.5'), 'gpt-5.5')
  assert.equal(localTag('ollama/lab/test'), 'lab/test:latest')
  assert.deepEqual(localMatches('glimmer muse').map((m) => m.name), ['Muse Glimmer 1.5'])
  assert.deepEqual(localMatches('QWEN3.5:4B').map((m) => m.name), ['Qwen 3.5'])
  assert.deepEqual(localMatches('claude'), [])
})

test('device selection respects CPU, external runtimes, automatic placement and host restrictions', () => {
  const gpus = [{ index: 0 }, { index: 1 }]
  const settings = { managed: true, gpus: [1] }
  assert.deepEqual(selectedDevices({ settings, gpus }), [gpus[1]])
  assert.deepEqual(selectedDevices({ settings, gpus, restricted: true }), [])
  for (const patch of [{ cpu: true }, { managed: false }, { gpus: [] }]) {
    assert.deepEqual(selectedDevices({ settings: { ...settings, ...patch }, gpus }), [])
  }
  assert.deepEqual(selectedDevices({ settings: { ...settings, gpus: [] }, gpus: [gpus[0]] }), [gpus[0]])
})

test('suggestions use available VRAM and avoid guesses for shared, missing or combined memory', () => {
  const gpu = (gib, used = 0) => ({ memory_mb: gib * 1024, used_mb: used * 1024 })
  assert.deepEqual(localPreset([gpu(11, 1)]), { model: 'qwen3.5:4b', context: 8192 })
  assert.deepEqual(localPreset([gpu(24)]), { model: 'gemma4:e4b', context: 16384 })
  assert.deepEqual(localPreset([gpu(48)]), { model: 'qwen4:latest', context: 32768 })
  assert.deepEqual(localPreset([gpu(48, 1)]), { model: 'muse-glimmer-1.5:latest', context: 32768 })
  assert.equal(localPreset([gpu(96)]).model, 'qwen4:latest')
  for (const gpus of [[], [{}], [gpu(2)], [gpu(96, 92)], [{ ...gpu(24), unified: true }], [gpu(8), gpu(8)]]) {
    assert.equal(localPreset(gpus), null)
  }
})
