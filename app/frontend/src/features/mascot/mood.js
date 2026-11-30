// What the mascot should show. The open session's working line and the end of its turn
// report here, and the one mascot on the page (beside the CryoPilot name) reads it.
import { create } from 'zustand'

export const useMascot = create((set) => ({
  /** 'logo' | 'thinking' | 'idle' while the open session's agent works; null otherwise. */
  mood: null,
  /** 'completed' | 'error' for a few seconds after a turn that this page watched has ended; null otherwise. */
  farewell: null,
  setMood: (mood) => set({ mood }),
  setFarewell: (farewell) => set({ farewell }),
}))
