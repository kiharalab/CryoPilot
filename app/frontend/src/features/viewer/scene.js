// What the viewer currently shows, published by ViewerPanel so other panels
// can ask "is this model loaded?" without reaching into Mol*.
import { create } from 'zustand'

export const useViewerScene = create(() => ({
  /** Layer snapshots from the controller: [{key, kind, label, url, status, visible, ...}] */
  layers: [],
  /** What the user clicked and selected in Mol*: {focus: residue|null, selection: {count, residues}} */
  picked: { focus: null, selection: { count: 0, residues: [] } },
  /** The Mol* controller once the viewer has started, else null. */
  controller: null,
}))

export function publishLayers(layers) {
  useViewerScene.setState({ layers })
}

export function publishPicked(picked) {
  useViewerScene.setState({ picked })
}

export function publishController(controller) {
  useViewerScene.setState({ controller })
}

/** True when a layer with this key has finished loading. */
export function useLayerReady(key) {
  return useViewerScene((state) => state.layers.some((layer) => layer.key === key && layer.status === 'ready'))
}
