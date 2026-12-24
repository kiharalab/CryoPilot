// Global app state (zustand). Feature components read slices with
// useApp((s) => s.thing) and call the actions below; nothing else talks to
// the router or the layout directly.
import { create } from 'zustand'
import { read as readStorage, write as writeStorage, readJSON, writeJSON } from '../lib/storage.js'
import { isActiveState, sessionState } from '../lib/format.js'
import { api } from '../lib/api.js'
import { closeTab, fileTabId, initialTabs, openTab, toggleTabs, pinTab, moveTab, reopenTab, notifyTab } from '../features/workbench/tabs.js'

const THEME_KEY = 'cryopilot-theme'
const PROJECT_KEY = 'cryopilot-project'
const UPDATE_RESTART_TIMEOUT_MS = 2 * 60 * 1000

const lastSession = (projectId) => `cryopilot-session:${projectId}`

export function applyTheme(choice) {
  const dark =
    choice === 'dark' || (choice === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  return dark ? 'dark' : 'light'
}

let viewerRequestId = 0
let toastId = 0

export const useApp = create((set, get) => ({
  // ------------------------------------------------------------- server data
  /** /api/setup payload; null until loaded. */
  setup: null,
  /** /api/update payload; null until loaded. */
  update: null,
  updateChecking: false,
  updateRestarting: false,
  projects: [],
  projectId: readStorage(PROJECT_KEY, null),
  /** The current project with .sessions and .directories, or null. */
  project: null,
  projectLoading: false,
  sessionPrefs: readJSON('cryopilot-session-prefs', {}),
  quickOpen: false,
  mapFocus: null,
  closedTabs: [],
  followAgent: readStorage('cryopilot-follow') !== 'off',

  // -------------------------------------------------------------- navigation
  /**
   * What the main column shows:
   *   {name: 'home'}                         new-session chooser
   *   {name: 'new-reconstruction'}           dataset card + goal composer
   *   {name: 'new-modeling', attachments?}   free-text composer
   *   {name: 'session', sessionId}           a conversation
   */
  view: { name: 'home' },

  // ------------------------------------------------------------------ layout
  sidebarOpen: true,
  workbenchOpen: true,
  bottomOpen: false,
  ...initialTabs(),
  /** 'terminal' | 'logs' */
  bottomTab: 'terminal',
  /**
   * A DAQ result the DAQ panel should select next: the CSV path relative to the
   * modeling workspace (as in api.daqResults().results[].path). Set by openDaq(),
   * cleared by the panel with clearDaqFocus() once it has selected it.
   */
  daqFocusPath: null,
  settingsOpen: false,
  /** 'general' | 'accounts' | 'reconstruction' | 'modeling' | 'alerts' | 'spending' | 'about' */
  settingsSection: 'general',
  theme: readStorage(THEME_KEY, 'system'),
  resolvedTheme: document.documentElement.dataset.theme || 'light',

  // ------------------------------------------------------------------ viewer
  /**
   * Queue of things to show in Mol*. The viewer drains it with takeViewerRequests().
   *   {kind:'volume', url, label, key?, sigma?, level?, color?, opacity?, format?:'ccp4'|'dscif', entryId?}
   *       sigma: level in σ above the mean; level: an absolute level, used when sigma is absent.
   *       Without either: the map's previous level, the EMDB recommended contour, or the level enclosing 1% of voxels.
   *   {kind:'structure', url, label, key?, format?:'pdb'|'mmcif', color?:'chain'|'daq', daqDomain?:[min,max], daqColors?}
   *       format is guessed from the label or URL when absent
   *   {kind:'focus', key?, chain, resnum, icode?}   key defaults to the newest model
   *   {kind:'remove', key}
   * `key` identifies a layer so a later request replaces it instead of adding a copy.
   */
  viewerRequests: [],

  // ------------------------------------------------------------------ toasts
  toasts: [],

  // ================================================================ actions
  async refreshSetup() {
    const setup = await api.setup()
    set({ setup })
    return setup
  },
  setSetup(setup) {
    set({ setup })
  },

  async refreshUpdate() {
    set({ update: await api.update() })
  },
  /** Settings > About: asks the website now instead of waiting for the daily check. */
  async checkUpdate() {
    set({ updateChecking: true })
    try {
      set({ update: await api.checkUpdate() })
    } catch (err) {
      get().toast({ tone: 'error', title: 'Could not check for updates.', description: err.message })
    } finally {
      set({ updateChecking: false })
    }
  },
  async installUpdate() {
    try {
      set({ update: await api.installUpdate() })
    } catch (err) {
      get().toast({ tone: 'error', title: err.message })
    }
  },
  /** Restarts into the installed update, and loads the new app once the server answers again. */
  async restartForUpdate() {
    const expected = get().update?.install?.version
    set({ updateRestarting: true })
    try {
      await api.restartForUpdate()
    } catch (err) {
      set({ updateRestarting: false })
      get().toast({ tone: 'error', title: err.message })
      return
    }
    const deadline = Date.now() + UPDATE_RESTART_TIMEOUT_MS
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 1000))
      try {
        const update = await api.update()
        if (update.current === expected) {
          window.location.reload()
          return
        }
      } catch {
        // The server is still restarting.
      }
    }
    set({ updateRestarting: false })
    get().toast({ tone: 'error', title: 'CryoPilot did not come back after the restart.', description: 'Check its terminal, or run: cryopilot log' })
  },

  async loadProjects(alertId) {
    const { projects } = await api.projects()
    set({ projects })
    const { projectId, view } = get()
    let next = projects.find((project) => project.id === projectId)?.id || projects[0]?.id
    // Resolve a notification before opening any workbench or consuming its URL.
    let target = alertId || view.sessionId
    if (target) {
      try {
        next = (await api.session(target)).project_id
      } catch (err) {
        if (err.status !== 404) throw err
        get().toast({ title: 'This session no longer exists.', tone: 'error' })
        target = null
      }
    }
    if (next) await get().selectProject(next, { keepView: next === projectId, sessionId: target || readStorage(lastSession(next)) })
    else set({ projectId: null, project: null, view: { name: 'home' }, ...initialTabs(), daqFocusPath: null })
    return projects
  },

  async selectProject(projectId, { keepView = false, sessionId = null } = {}) {
    const previous = { projectId: get().projectId, project: get().project, view: get().view }
    writeStorage(PROJECT_KEY, projectId)
    // Without keepView the old project goes at once, so nothing keeps showing
    // (or writing to) it while projectId already names the new one.
    set({
      projectId,
      projectLoading: true,
      ...(keepView ? {} : { project: null, view: { name: 'home' }, ...initialTabs(), daqFocusPath: null }),
    })
    try {
      const project = await api.project(projectId)
      if (get().projectId === projectId) {
        set({ project, projectLoading: false })
        if (sessionId && project.sessions?.some((s) => s.id === sessionId)) get().openSession(sessionId)
      }
      return project
    } catch (err) {
      // Go back to the project that was open, unless the user has moved on.
      if (get().projectId === projectId) {
        writeStorage(PROJECT_KEY, previous.projectId)
        set({ ...previous, projectLoading: false })
      }
      throw err
    }
  },

  /**
   * Bring the sidebar up to date with sessions that are not open. Only the open
   * session has a live feed, so the others would otherwise keep the state they
   * had when the project loaded, and a finished run would look busy.
   */
  async refreshSessions() {
    const { project, projectId } = get()
    if (!project || project.id !== projectId) return
    const { sessions } = await api.projectSessions(projectId)
    const current = get()
    if (current.project?.id !== projectId) return
    const before = new Map(project.sessions.map((s) => [s.id, s]))
    const remote = new Map(sessions.map((s) => [s.id, s]))
    const prefs = { ...current.sessionPrefs }
    let changed = false
    const open = current.view.sessionId
    // Preserve changes made locally during the request, including creates and deletes.
    for (const s of current.project.sessions) {
      const fresh = remote.get(s.id)
      if (s !== before.get(s.id) || (s.id === open && fresh)) remote.set(s.id, s)
      else if (fresh && isActiveState(sessionState(s)) && !isActiveState(sessionState(fresh))) {
        prefs[s.id] = { ...prefs[s.id], unread: true }
        changed = true
      }
    }
    const local = new Set(current.project.sessions.map((s) => s.id))
    for (const id of before.keys()) if (!local.has(id)) remote.delete(id)
    const deleted = open && before.has(open) && !remote.has(open)
    if (changed) writeJSON('cryopilot-session-prefs', prefs)
    set({
      project: { ...current.project, sessions: [...remote.values()] },
      ...(changed && { sessionPrefs: prefs }),
      ...(deleted && { view: { name: 'home' } }),
    })
  },

  setSessionPrefs(id, patch) {
    const prefs = get().sessionPrefs
    const sessionPrefs = { ...prefs, [id]: { ...prefs[id], ...patch } }
    writeJSON('cryopilot-session-prefs', sessionPrefs)
    set({ sessionPrefs })
  },

  async refreshProject() {
    const { projectId } = get()
    if (!projectId) return null
    const project = await api.project(projectId)
    if (get().projectId === projectId) set({ project })
    return project
  },

  async createProject(body) {
    const project = await api.createProject(body)
    set((state) => ({ projects: [project, ...state.projects] }))
    await get().selectProject(project.id)
    return project
  },

  /**
   * Merge a partial session (from SSE or an API response) into the current project.
   * A session of another project is ignored; a session the list does not have yet
   * is added only when the patch is a whole session (it has `kind` and `project_id`).
   */
  patchSession(patch) {
    if (!patch?.id) return
    set((state) => {
      if (!state.project) return {}
      if (patch.project_id && patch.project_id !== state.project.id) return {}
      const sessions = state.project.sessions || []
      const index = sessions.findIndex((session) => session.id === patch.id)
      if (index === -1 && !(patch.kind && patch.project_id)) return {}
      const nextSessions =
        index === -1
          ? [patch, ...sessions]
          : sessions.map((session) =>
              session.id === patch.id
                ? { ...session, ...patch, runtime: { ...(session.runtime || {}), ...(patch.runtime || {}) } }
                : session,
            )
      return { project: { ...state.project, sessions: nextSessions } }
    })
  },

  removeSession(sessionId) {
    set((state) => ({
      project: state.project
        ? { ...state.project, sessions: (state.project.sessions || []).filter((session) => session.id !== sessionId) }
        : state.project,
      view: state.view.name === 'session' && state.view.sessionId === sessionId ? { name: 'home' } : state.view,
    }))
  },

  navigate(view) {
    writeStorage(lastSession(get().projectId), view.sessionId)
    set({ view })
  },
  openSession(sessionId) {
    if (get().sessionPrefs[sessionId]?.unread) get().setSessionPrefs(sessionId, { unread: false })
    get().navigate({ name: 'session', sessionId })
  },

  // ---------------------------------------------------------------- layout
  toggleSidebar(open) {
    set((state) => ({ sidebarOpen: open ?? !state.sidebarOpen }))
  },
  toggleWorkbench(open) {
    set((state) => toggleTabs(state, open))
  },
  toggleBottom(open, tab) {
    set((state) => ({ bottomOpen: open ?? !state.bottomOpen, ...(tab ? { bottomTab: tab } : {}) }))
  },
  setBottomTab(bottomTab) {
    set({ bottomTab, bottomOpen: true })
  },
  setWorkbenchTab(value) {
    set((state) => openTab(state, value))
  },
  closeWorkbenchTab(value) {
    set((state) => closeTab(state, value))
  },
  pinWorkbenchTab: (value) => set((state) => pinTab(state, value)),
  moveWorkbenchTab: (from, to) => set((state) => moveTab(state, from, to)),
  reopenWorkbenchTab: () => set(reopenTab),
  setFollowAgent(followAgent) {
    writeStorage('cryopilot-follow', followAgent ? 'on' : 'off')
    set({ followAgent })
  },
  revealTool(value) {
    set((state) => state.followAgent ? openTab(state, value) : notifyTab(state, value))
  },
  openJob(sessionId, uid) {
    set((state) => ({ ...openTab(state, 'maps'), mapFocus: { sessionId, uid } }))
  },
  /** Bring the DAQ tab forward and ask it to select this result (see daqFocusPath). */
  openDaq(path) {
    set((state) => ({ ...openTab(state, 'daq'), daqFocusPath: path }))
  },
  clearDaqFocus() {
    set({ daqFocusPath: null })
  },
  openFile(file) {
    set((state) => openTab(state, fileTabId(file), file))
  },
  closeFile(file) {
    set((state) => closeTab(state, fileTabId(file), true))
  },
  openSettings(section = 'general') {
    set({ settingsOpen: true, settingsSection: section })
  },
  closeSettings() {
    set({ settingsOpen: false })
  },
  setSettingsSection(settingsSection) {
    set({ settingsSection })
  },
  setTheme(theme) {
    writeStorage(THEME_KEY, theme)
    set({ theme, resolvedTheme: applyTheme(theme) })
  },
  syncSystemTheme() {
    set({ resolvedTheme: applyTheme(get().theme) })
  },

  // ---------------------------------------------------------------- viewer
  /**
   * Show something in Mol* and bring the viewer tab forward. With reveal: false the
   * request waits for the viewer without changing the tab (the panel state sync uses this).
   */
  showInViewer(request, { reveal = true } = {}) {
    viewerRequestId += 1
    const quiet = !reveal || ['focus', 'remove', 'visible', 'color'].includes(request.kind)
    set((state) => ({
      viewerRequests: [...state.viewerRequests, { ...request, id: viewerRequestId }],
      ...(!quiet && openTab(state, 'viewer')),
    }))
  },
  takeViewerRequests() {
    const requests = get().viewerRequests
    if (requests.length) set({ viewerRequests: [] })
    return requests
  },

  // ---------------------------------------------------------------- toasts
  /** toast('Saved') or toast({title, description, tone:'error'|'success'|'neutral'}) */
  toast(input) {
    toastId += 1
    const toast = typeof input === 'string' ? { title: input } : input
    const entry = { tone: 'neutral', ...toast, id: toastId }
    set((state) => ({ toasts: [...state.toasts.slice(-3), entry] }))
    setTimeout(() => get().dismissToast(entry.id), toast.duration || (entry.tone === 'error' ? 7000 : 3500))
    return entry.id
  },
  dismissToast(id) {
    set((state) => ({ toasts: state.toasts.filter((toast) => toast.id !== id) }))
  },
}))

/** The session object for the current view, from the loaded project. */
export function useCurrentSession() {
  return useApp((state) =>
    state.view.name === 'session' ? (state.project?.sessions || []).find((session) => session.id === state.view.sessionId) || null : null,
  )
}
