// Opens a project file where it is best seen: models and maps in the viewer,
// DAQ score tables in the DAQ tab, FASTA files in the Sequence tab, alignments
// in the MSA tab, and everything else in a preview tab. Used by the Files tab
// and by links in the conversation.
import { api } from '../../lib/api'
import { basename } from '../../lib/format'
import { useApp } from '../../store/app'
import { useDaq } from '../daq/store'
import { openAlignment, openSequence } from '../workbench/store'
import { viewerRequestForFile } from './fileTypes'
import { fileDestination, resolveFileLink } from './links'

export async function openProjectFile(projectId, { root, path, name }) {
  const label = name || basename(path)
  const app = useApp.getState()
  if (projectId !== app.projectId) return
  const destination = fileDestination(label)
  if (destination === 'viewer' && !label.toLowerCase().endsWith('.gz')) {
    app.showInViewer(viewerRequestForFile(api.fileUrl(projectId, root, path), root, path, label))
    return
  }
  if (destination === 'msa') return openAlignment({ root, path })
  if (destination === 'sequence') return openSequence({ root, path })
  if (destination === 'daq-or-preview' && root === 'modeling') {
    try {
      await useDaq.getState().loadResults(projectId)
    } catch {
      // previewed as a table below
    }
    if (useApp.getState().view !== app.view || useApp.getState().projectId !== projectId) return
    if (useDaq.getState().results?.some((result) => result.path === path)) {
      app.openDaq(path)
      return
    }
  }
  app.openFile({ root, path, name: label })
}

// The project's folders, for absolute paths in links; fetched once per project.
const rootsByProject = new Map()

function projectRoots(projectId) {
  if (!rootsByProject.has(projectId)) {
    const pending = api.fileRoots(projectId).catch((err) => {
      rootsByProject.delete(projectId)
      throw err
    })
    rootsByProject.set(projectId, pending)
  }
  return rootsByProject.get(projectId)
}

/** True when a link points at a file the app can open itself, not a web page. */
export function isFileLink(href) {
  const text = String(href || '').trim()
  if (!text || text.startsWith('#')) return false
  if (/^file:/i.test(text) || !/^[a-z][a-z0-9+.-]*:/i.test(text)) return true
  try {
    const url = new URL(text)
    return url.origin === window.location.origin && url.pathname.includes('/files/raw')
  } catch {
    return false
  }
}

/** Opens the file a link in the conversation points at, or says why it cannot. */
export async function openFileLink(href, { projectId, workspace }) {
  const app = useApp.getState()
  if (!projectId) return
  let roots = []
  try {
    roots = await projectRoots(projectId)
  } catch {
    // relative links still resolve
  }
  if (useApp.getState().view !== app.view || useApp.getState().projectId !== projectId) return
  const file = resolveFileLink(href, { origin: window.location.origin, roots, workspace })
  if (!file) {
    app.toast({ title: 'This file is not in the project', description: String(href), tone: 'error' })
    return
  }
  await openProjectFile(projectId, file)
}
