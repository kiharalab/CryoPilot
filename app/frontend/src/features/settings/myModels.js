// My models: the models the pickers offer. The server sends the catalogue
// (every model a user can add, with its provider) and the user's list in the
// setup payload; these helpers search, group, and pick from them.

/** The providers in the order the app lists them, with the names shown for them. */
export const PROVIDERS = [
  { service: 'ollama', label: 'Local · Ollama', aliases: 'local gemma qwen' },
  { service: 'openai', label: 'OpenAI', keyName: 'OpenAI', aliases: 'gpt chatgpt' },
  { service: 'anthropic', label: 'Anthropic', keyName: 'Anthropic', aliases: 'claude' },
  { service: 'gemini', label: 'Google', keyName: 'Gemini', aliases: 'gemini google' },
]

/** The service whose API key runs a model: Claude models run on Anthropic, Gemini models on Google. */
export function modelService(model) {
  const name = String(model || '')
  if (name.startsWith('ollama/')) return 'ollama'
  if (name.startsWith('claude-')) return 'anthropic'
  if (name.startsWith('gemini-')) return 'gemini'
  return 'openai'
}

export function providerInfo(service) {
  return PROVIDERS.find((provider) => provider.service === service) || PROVIDERS[0]
}

/** Catalogue entries whose name, or whose provider's name, contains every word of `query`. */
export function searchCatalogue(catalogue, query) {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return catalogue
  return catalogue.filter((entry) => {
    const provider = providerInfo(entry.provider)
    const text = `${entry.id} ${entry.provider} ${provider.label} ${provider.aliases}`.toLowerCase()
    return words.every((word) => text.includes(word))
  })
}

/**
 * Model names grouped by provider, in the providers' order: [{service, label, models}].
 * Providers with no models are left out; each group keeps the order given.
 */
export function groupModels(models) {
  return PROVIDERS.map((provider) => ({
    service: provider.service,
    label: provider.label,
    models: models.filter((model) => modelService(model) === provider.service),
  })).filter((group) => group.models.length)
}

/**
 * What a model picker lists: My models, then `selected` when it is not one of
 * them (a session or a default that keeps a model the user has since removed).
 */
export function pickerModels(myModels, selected) {
  const list = [...(myModels || [])]
  if (selected && !list.includes(selected)) list.push(selected)
  return list
}

/**
 * The model a new session starts on: the default when it is in My models,
 * otherwise the first of My models. With My models empty, the default.
 */
export function initialModel(defaultModel, myModels) {
  const list = myModels || []
  if (!list.length || list.includes(defaultModel)) return defaultModel
  return list[0]
}

/** My models with `added` joined at the end, in catalogue order, without repeats. */
export function addModels(myModels, added, catalogue) {
  const order = catalogue.map((entry) => entry.id)
  const fresh = order.filter((id) => added.includes(id) && !myModels.includes(id))
  return [...myModels, ...fresh]
}
