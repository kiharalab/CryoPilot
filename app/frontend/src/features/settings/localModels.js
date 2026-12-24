// Approximate Ollama download sizes in decimal GB. Installed sizes come from /api/tags.
// A download size is not a VRAM requirement. Context and runner allocations vary by host.
export const localFamilies = [
  { name: 'Muse Glimmer 1.5', variants: [['muse-glimmer-1.5:latest', '30B', 19.2]] },
  { name: 'Gemma 4', variants: [
    ['gemma4:e2b', 'E2B', 4.6], ['gemma4:e4b', 'E4B', 6.6], ['gemma4:12b', '12B', 8],
    ['gemma4:26b', '26B', 18.7], ['gemma4:31b', '31B', 20.4],
  ] },
  { name: 'Qwen 4', variants: [['qwen4:latest', '35B A3B', 37]] },
  { name: 'Qwen 3.5', variants: [['qwen3.5:2b', '2B', 2.7], ['qwen3.5:4b', '4B', 3.3], ['qwen3.5:9b', '9B', 6.6]] },
  { name: 'Qwen 3.6', variants: [['qwen3.6:27b', '27B', 17.8], ['qwen3.6:35b', '35B', 22.6]] },
]

export function localTag(id) {
  const tag = id.replace(/^ollama\//, '')
  return tag.includes(':') ? tag : tag + ':latest'
}

export function modelLabel(id) {
  if (!id?.startsWith('ollama/')) return id
  const tag = localTag(id)
  for (const family of localFamilies) {
    const variant = family.variants.find(([name]) => name === tag)
    if (variant) return `${family.name} · ${variant[1]}`
  }
  return tag.replace(/:latest$/, '')
}

export function localMatches(query) {
  const words = query.toLowerCase().trim().split(/\s+/)
  return localFamilies.filter(({ name, variants }) => variants.some(([tag, size]) => {
    const text = `local ollama ${name} ${size} ${tag}`.toLowerCase()
    return words.every((word) => text.includes(word))
  }))
}

export function selectedDevices({ settings, gpus, restricted }) {
  if (settings.cpu || restricted || !settings.managed) return []
  const selected = settings.gpus
  return gpus.filter((gpu) => selected.includes(gpu.index) || (!selected.length && gpus.length === 1))
}

export function localPreset(devices) {
  // For multiple GPUs we cannot assume the runner can combine their memory.
  const gpu = devices.length === 1 && devices[0]
  if (!gpu?.memory_mb || gpu.used_mb == null || gpu.unified) return null
  const free = (gpu.memory_mb - gpu.used_mb) / 1024
  if (free < 6) return null
  if (free < 12) return { context: 8192, model: 'qwen3.5:4b' }
  if (free < 26) return { context: 16384, model: 'gemma4:e4b' }
  return { context: 32768, model: free < 48 ? 'muse-glimmer-1.5:latest' : 'qwen4:latest' }
}
