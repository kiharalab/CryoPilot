import assert from 'node:assert/strict'
import { test } from 'node:test'
import { addModels, groupModels, initialModel, modelService, pickerModels, searchCatalogue } from './myModels.js'

const CATALOGUE = [
  { id: 'gpt-5.5', provider: 'openai' },
  { id: 'gpt-6.2-astra', provider: 'openai' },
  { id: 'claude-opus-5-5', provider: 'anthropic' },
  { id: 'claude-sonnet-5-5', provider: 'anthropic' },
  { id: 'gemini-4-neon', provider: 'gemini' },
]

const ids = (entries) => entries.map((entry) => entry.id)

test('search matches part of a model name', () => {
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'opus')), ['claude-opus-5-5'])
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'GPT-6')), ['gpt-6.2-astra'])
})

test('search matches a provider by its id, its name, or the family name', () => {
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'anthropic')), ['claude-opus-5-5', 'claude-sonnet-5-5'])
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'google')), ['gemini-4-neon'])
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'openai')), ['gpt-5.5', 'gpt-6.2-astra'])
})

test('every word of the search must match', () => {
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'claude sonnet')), ['claude-sonnet-5-5'])
  assert.deepEqual(ids(searchCatalogue(CATALOGUE, 'claude neon')), [])
})

test('an empty search lists the whole catalogue', () => {
  assert.equal(searchCatalogue(CATALOGUE, '  ').length, CATALOGUE.length)
})

test('models are grouped by provider in the providers order, empty groups left out', () => {
  const groups = groupModels(['claude-opus-5-5', 'gpt-5.5', 'claude-sonnet-5-5'])
  assert.deepEqual(groups, [
    { service: 'openai', label: 'OpenAI', models: ['gpt-5.5'] },
    { service: 'anthropic', label: 'Anthropic', models: ['claude-opus-5-5', 'claude-sonnet-5-5'] },
  ])
  assert.deepEqual(groupModels([]), [])
})

test('the picker lists My models, and the selected model when it is not one of them', () => {
  assert.deepEqual(pickerModels(['gpt-5.5', 'claude-opus-5-5'], 'gpt-5.5'), ['gpt-5.5', 'claude-opus-5-5'])
  assert.deepEqual(pickerModels(['claude-opus-5-5'], 'gpt-5.4'), ['claude-opus-5-5', 'gpt-5.4'])
  assert.deepEqual(pickerModels([], ''), [])
})

test('a new session starts on the default when it is in My models, else the first of them', () => {
  assert.equal(initialModel('gpt-5.5', ['claude-opus-5-5', 'gpt-5.5']), 'gpt-5.5')
  assert.equal(initialModel('gpt-5.5', ['claude-opus-5-5', 'gemini-4-neon']), 'claude-opus-5-5')
  assert.equal(initialModel('gpt-5.5', []), 'gpt-5.5')
})

test('added models join the end in catalogue order without repeats', () => {
  assert.deepEqual(addModels(['claude-opus-5-5'], ['gemini-4-neon', 'gpt-5.5', 'claude-opus-5-5'], CATALOGUE), [
    'claude-opus-5-5',
    'gpt-5.5',
    'gemini-4-neon',
  ])
})

test('local models keep their tags, group together and work as defaults', () => {
  const mine = ['ollama/qwen4:latest', 'ollama/gemma4:31b']
  assert.equal(modelService(mine[0]), 'ollama')
  assert.deepEqual(groupModels(mine), [{ service: 'ollama', label: 'Local · Ollama', models: mine }])
  assert.equal(initialModel(mine[1], mine), mine[1])
  assert.deepEqual(pickerModels([], mine[0]), [mine[0]])
})

test('hosted models keep their providers', () => {
  assert.equal(modelService('claude-opus-5-5'), 'anthropic')
  assert.equal(modelService('gemini-4-neon'), 'gemini')
  assert.equal(modelService('gpt-5.5'), 'openai')
  assert.equal(modelService(undefined), 'openai')
})
