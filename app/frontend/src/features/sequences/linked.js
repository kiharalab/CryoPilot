// The model the Sequence and MSA panels link to: the DAQ-coloured model when
// it is in the viewer, else the newest visible model. Clicking a residue focuses
// it there; the residue focused in the viewer is marked in the panels.
import { useMemo } from 'react'
import { useApp } from '../../store/app'
import { DAQ_MODEL_KEY } from '../daq/actions'
import { useViewerScene } from '../viewer/scene'

export function useLinkedModel() {
  const layers = useViewerScene((state) => state.layers)
  const controller = useViewerScene((state) => state.controller)
  const ready = layers.filter((layer) => layer.kind === 'structure' && layer.status === 'ready')
  const visible = ready.filter((layer) => layer.visible !== false)
  const layer = visible.find((layer) => layer.key === DAQ_MODEL_KEY) || visible[visible.length - 1] || ready[ready.length - 1] || null
  const key = layer?.key || null
  const url = layer?.url || null
  const label = layer?.label || ''
  return useMemo(() => {
    if (!key || !controller?.chainSequences) return null
    return { key, label, chains: controller.chainSequences(key) }
    // The url changes when a layer of the same key is loaded again.
  }, [key, url, label, controller])
}

/** The residue focused in the viewer, when it is on the linked model. */
export function useFocusedResidue(model) {
  const focus = useViewerScene((state) => state.picked?.focus || null)
  if (!focus || !model || (focus.key && focus.key !== model.key)) return null
  return focus
}

/** Focuses a residue of the linked model; `reveal` brings the Viewer tab forward. */
export function focusResidueInViewer(model, residue, reveal = false) {
  if (!model || !residue) return
  const app = useApp.getState()
  // A focus request never switches tabs by itself.
  app.showInViewer({ kind: 'focus', key: model.key, chain: residue.chain, resnum: residue.resnum, icode: residue.icode || '' }, { reveal: false })
  if (reveal) app.setWorkbenchTab('viewer')
}

export function sameResidue(a, b) {
  return Boolean(a && b && String(a.chain) === String(b.chain) && Number(a.resnum) === Number(b.resnum) && String(a.icode || '') === String(b.icode || ''))
}
