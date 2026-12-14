// Links the agents write in their answers, resolved to files of the project.
// The modeling agent writes paths relative to its workspace (outputs/model.cif);
// either agent may write absolute paths, file:// URLs, or links to this
// server's file URLs. Pure functions without imports, so node tests can load them.

const SCHEME = /^[a-z][a-z0-9+.-]*:/i
const ALIGNMENT = ['.a3m', '.sto', '.stockholm', '.aln', '.clustal', '.afa', '.msa']

export function isAlignment(name = '') {
  const lower = String(name).toLowerCase()
  return ALIGNMENT.some((suffix) => lower.endsWith(suffix))
}

function clean(path) {
  let text = String(path || '').replace(/[?#].*$/, '')
  try {
    text = decodeURIComponent(text)
  } catch {
    // keep it as written
  }
  return text
}

/**
 * {root, path} for a link, or null when it is not a file of this project's
 * folders (a web page, a mail address, a path outside every root).
 *   href       the link as written
 *   origin     this page's origin, for links to the server's own file URLs
 *   roots      [{key, path}] of the project (absolute server paths)
 *   workspace  the modeling agent's "workspaces/<slug>" (modeling sessions only)
 */
export function resolveFileLink(href, { origin = '', roots = [], workspace = null } = {}) {
  const text = String(href || '').trim()
  if (!text || text.startsWith('#')) return null
  if (SCHEME.test(text) && !/^file:/i.test(text)) {
    let url
    try {
      url = new URL(text)
    } catch {
      return null
    }
    if (!origin || url.origin !== origin) return null
    return serverFile(url)
  }
  if (text.startsWith('/api/')) return serverFile(new URL(text, 'http://local'))
  const path = clean(text.replace(/^file:\/\//i, ''))
  if (!path) return null
  if (path.startsWith('/')) {
    // The longest root that holds the path wins: roots can nest.
    let best = null
    for (const root of roots) {
      const base = String(root.path || '').replace(/\/+$/, '')
      if (base && (path === base || path.startsWith(`${base}/`)) && (!best || base.length > best.base.length)) best = { base, key: root.key }
    }
    if (best) {
      const rest = path.slice(best.base.length).replace(/^\/+/, '')
      return rest ? { root: best.key, path: rest } : null
    }
    return null
  }
  if (!workspace) return null
  const marker = `${String(workspace).replace(/^\.?\/+|\/+$/g, '')}/`
  const relative = path.replace(/^\.\//, '')
  const inside = relative.startsWith(marker) ? relative.slice(marker.length) : relative
  if (!inside || inside.startsWith('~') || inside.split('/').includes('..')) return null
  return { root: 'modeling', path: inside }
}

function serverFile(url) {
  if (!/^\/api\/projects\/[^/]+\/files\/raw$/.test(url.pathname)) return null
  const root = url.searchParams.get('root')
  const path = url.searchParams.get('path')
  return root && path ? { root, path } : null
}

/** Where a file opens: 'viewer' | 'sequence' | 'msa' | 'daq-or-preview' | 'preview'. */
export function fileDestination(name = '') {
  const lower = String(name).toLowerCase()
  if (/\.(pdb|ent|cif|mmcif|mrc|map|ccp4)$/.test(lower)) return 'viewer'
  if (isAlignment(lower)) return 'msa'
  if (/\.(fasta|fa|faa|fas|fna|seq)$/.test(lower)) return 'sequence'
  if (lower.endsWith('.csv')) return 'daq-or-preview'
  return 'preview'
}
