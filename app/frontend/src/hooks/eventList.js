// The records a session view holds (modeling events, reconstruction items):
// merged in id order as they arrive from the history, catch-up requests, and
// the live feed, and minus the ones the server took back. Pure functions.

/** `existing` plus the records of `incoming` it lacks, in id order; skips ids in `removed`. */
export function mergeById(existing, incoming, removed = null) {
  if (!incoming?.length) return existing
  const seen = new Set(existing.map((entry) => entry.id))
  const additions = incoming.filter((entry) => !seen.has(entry.id) && !removed?.has(entry.id))
  if (!additions.length) return existing
  const merged = [...existing, ...additions]
  // A live event can arrive before the catch-up request that fetches the
  // records published just before it; keep the records in id order so tool
  // calls still precede their outputs.
  const last = existing[existing.length - 1]?.id
  if (additions.some((entry) => entry.id < last)) merged.sort((a, b) => a.id - b.id)
  return merged
}

/**
 * Drops the record with this id. Returns {list, removed}: `removed` is the
 * record that was dropped, or null when the list did not hold it.
 */
export function removeById(existing, id) {
  const index = existing.findIndex((entry) => entry.id === id)
  if (index === -1) return { list: existing, removed: null }
  return { list: [...existing.slice(0, index), ...existing.slice(index + 1)], removed: existing[index] }
}
