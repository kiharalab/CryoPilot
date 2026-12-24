// The main window: sidebar | conversation | workbench (viewer, maps, DAQ,
// files) over the terminal. Every divider can be dragged; the sidebar, the
// workbench, and the terminal also collapse from the keyboard. On a narrow
// screen, such as a phone, the sidebar and the right column open over the
// conversation instead.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Group, Panel, Separator, useDefaultLayout, useGroupRef, usePanelRef } from 'react-resizable-panels'
import { useApp } from '../store/app'
import { cx } from '../lib/cx'
import { hasModKey } from '../lib/platform'
import { SettingsDialog } from '../features/settings/SettingsDialog'
import { startWorkbenchSync } from '../features/workbench/store'
import { Sidebar } from './Sidebar'
import { MainColumn } from './MainColumn'
import { QuickOpen } from './QuickOpen'
import { RightColumn } from './RightColumn'

const safeStorage = {
  getItem(key) {
    try {
      return localStorage.getItem(key)
    } catch {
      return null
    }
  },
  setItem(key, value) {
    try {
      localStorage.setItem(key, value)
    } catch {
      // layout is simply not remembered
    }
  },
}

/** Workbench over terminal when both are open, until the user drags the divider. */
const DEFAULT_SPLIT = { workbench: 64, bottom: 36 }

/**
 * Narrower than the minimum widths of the three columns (216 + 380 + 320 px),
 * the side columns cannot open beside the conversation, so they open over it.
 */
const COMPACT_QUERY = '(max-width: 919px)'

/** Shortcuts that also work while typing; the others leave text fields alone. */
const TYPING_SHORTCUTS = new Set(['k', ',', 'p', 'shift+e'])

function isTextEntry(target) {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable || target instanceof HTMLTextAreaElement) return true
  return target instanceof HTMLInputElement && !['checkbox', 'radio', 'button', 'submit', 'reset', 'range', 'color', 'file'].includes(target.type)
}

function useMediaQuery(query) {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const media = window.matchMedia(query)
    const onChange = () => setMatches(media.matches)
    onChange()
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [query])
  return matches
}

/**
 * Keeps a collapsible panel of the column group in step with an open/closed
 * flag in the store. Once measured, expand() restores the user's own split.
 * Only use the default size when starting with a collapsed saved layout.
 */
function useCollapsible(panelRef, open, setOpen, preferred) {
  const synced = useRef(false)
  useEffect(() => {
    const panel = panelRef.current
    if (!panel) return
    if (open && panel.isCollapsed()) {
      if (synced.current) panel.expand()
      else panel.resize(preferred)
    }
    if (!open && !panel.isCollapsed()) panel.collapse()
    synced.current = true
  }, [open, panelRef, preferred])
  return (size) => {
    if (!synced.current) return
    const collapsed = size.inPixels < 1
    if (collapsed && open) setOpen(false)
    if (!collapsed && !open) setOpen(true)
  }
}

export function Workspace() {
  // The workbench panels follow the open session's stored state (see features/workbench).
  useEffect(() => startWorkbenchSync(), [])
  const loadProjects = useApp((state) => state.loadProjects)
  const toast = useApp((state) => state.toast)
  const toggleSidebar = useApp((state) => state.toggleSidebar)
  const toggleWorkbench = useApp((state) => state.toggleWorkbench)
  const toggleBottom = useApp((state) => state.toggleBottom)
  const openSettings = useApp((state) => state.openSettings)
  const navigate = useApp((state) => state.navigate)
  const compact = useMediaQuery(COMPACT_QUERY)

  // Move the same workbench between layouts. Remounting it at the breakpoint
  // would dispose the Mol* scene and reset every open preview.
  const [workbenchHost] = useState(() => {
    const host = document.createElement('div')
    host.className = 'h-full'
    return host
  })
  const mountWorkbench = useCallback((slot) => slot?.append(workbenchHost), [workbenchHost])
  const Layout = compact ? Overlays : Columns

  useEffect(() => {
    const url = new URL(window.location.href)
    const session = url.searchParams.get('session')
    loadProjects(session).then(() => {
      if (session) {
        url.searchParams.delete('session')
        window.history.replaceState(null, '', url)
      }
    }).catch((err) => toast({ title: 'Could not load projects', description: err.message, tone: 'error' }))
  }, [loadProjects, toast])

  const shortcuts = useMemo(
    () => ({
      b: () => toggleSidebar(),
      j: () => toggleBottom(),
      '\\': () => toggleWorkbench(),
      ',': () => openSettings(),
      p: () => useApp.setState({ quickOpen: true }),
      'shift+e': () => useApp.getState().reopenWorkbenchTab(),
      k: () => navigate({ name: 'home' }),
    }),
    [toggleSidebar, toggleBottom, toggleWorkbench, openSettings, navigate],
  )

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.defaultPrevented || !hasModKey(event) || event.altKey) return
      const key = (event.shiftKey ? 'shift+' : '') + event.key.toLowerCase()
      const action = shortcuts[key]
      if (!action) return
      const target = event.target instanceof Element ? event.target : null
      // Leave keys to the terminal while it has focus, and to open dialogs.
      if (target?.closest('.xterm, [role="dialog"]')) return
      if (isTextEntry(target) && !TYPING_SHORTCUTS.has(key)) return
      event.preventDefault()
      action()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [shortcuts])

  return (
    <div className="flex h-full bg-canvas text-fg">
      <Layout mountWorkbench={mountWorkbench} />
      {createPortal(<RightColumn.Workbench />, workbenchHost)}
      <QuickOpen compact={compact} />
      <SettingsDialog />
    </div>
  )
}

/** Wide screens: the three columns side by side, with draggable dividers. */
function Columns({ mountWorkbench }) {
  const sidebarOpen = useApp((state) => state.sidebarOpen)
  const workbenchOpen = useApp((state) => state.workbenchOpen)
  const bottomOpen = useApp((state) => state.bottomOpen)
  const toggleSidebar = useApp((state) => state.toggleSidebar)
  const toggleWorkbench = useApp((state) => state.toggleWorkbench)
  const toggleBottom = useApp((state) => state.toggleBottom)

  const sidebarRef = usePanelRef()
  const rightRef = usePanelRef()
  const innerRef = useGroupRef()

  const outer = useDefaultLayout({ id: 'cryopilot-columns', storage: safeStorage, onlySaveAfterUserInteractions: true })
  // Only the user's own split is saved; the full-height layouts below come from the store.
  const inner = useDefaultLayout({ id: 'cryopilot-right', storage: safeStorage, onlySaveAfterUserInteractions: true })
  const split = useRef(null)
  if (split.current === null) {
    const saved = inner.defaultLayout
    split.current = saved?.workbench >= 1 && saved?.bottom >= 1 ? { workbench: saved.workbench, bottom: saved.bottom } : DEFAULT_SPLIT
  }

  // The right column collapses as a whole when neither the workbench nor the
  // terminal is open. Inside it the two always fill the height, so they are
  // laid out from the store instead of collapsing one by one.
  const rightOpen = workbenchOpen || bottomOpen
  const onSidebarResize = useCollapsible(sidebarRef, sidebarOpen, toggleSidebar, 264)
  const onRightResize = useCollapsible(
    rightRef,
    rightOpen,
    (open) => {
      if (!open) {
        toggleWorkbench(false)
        toggleBottom(false)
      } else if (!workbenchOpen && !bottomOpen) {
        toggleWorkbench(true)
      }
    },
    '42%',
  )

  useEffect(() => {
    const group = innerRef.current
    if (!group || !rightOpen) return
    const current = group.getLayout()
    let target
    if (workbenchOpen && bottomOpen) {
      if (current.workbench >= 1 && current.bottom >= 1) return
      target = split.current
    } else {
      target = workbenchOpen ? { workbench: 100, bottom: 0 } : { workbench: 0, bottom: 100 }
    }
    if (current.workbench === target.workbench && current.bottom === target.bottom) return
    group.setLayout(target)
  }, [innerRef, rightOpen, workbenchOpen, bottomOpen])

  // Only a drag or a key press on the divider changes what is open.
  const onInnerLayoutChanged = (layout, meta) => {
    inner.onLayoutChanged(layout, meta)
    if (!meta.isUserInteraction) return
    const workbench = layout.workbench >= 1
    const bottom = layout.bottom >= 1
    if (workbench && bottom) split.current = { workbench: layout.workbench, bottom: layout.bottom }
    toggleWorkbench(workbench)
    toggleBottom(bottom)
  }

  return (
    <Group
      orientation="horizontal"
      id="cryopilot-columns"
      defaultLayout={outer.defaultLayout}
      onLayoutChanged={outer.onLayoutChanged}
    >
      <Panel
        id="sidebar"
        panelRef={sidebarRef}
        defaultSize={264}
        minSize={216}
        maxSize={420}
        collapsible
        collapsedSize={0}
        groupResizeBehavior="preserve-pixel-size"
        onResize={onSidebarResize}
        className="bg-sidebar"
      >
        <Sidebar />
      </Panel>
      <Separator className="resize-handle" />
      <Panel id="main" minSize={380}>
        <MainColumn />
      </Panel>
      <Separator className="resize-handle" />
      <Panel id="right" panelRef={rightRef} defaultSize="42%" minSize={320} collapsible collapsedSize={0} onResize={onRightResize}>
        <Group
          orientation="vertical"
          id="cryopilot-right"
          groupRef={innerRef}
          defaultLayout={inner.defaultLayout}
          onLayoutChanged={onInnerLayoutChanged}
        >
          <Panel id="workbench" defaultSize="64%" minSize={160} collapsible collapsedSize={0}>
            <div ref={mountWorkbench} className="h-full" />
          </Panel>
          <Separator className="resize-handle" />
          <Panel id="bottom" defaultSize="36%" minSize={120} collapsible collapsedSize={0}>
            <RightColumn.Bottom />
          </Panel>
        </Group>
      </Panel>
    </Group>
  )
}

/**
 * Narrow screens: the conversation fills the window, the sidebar slides in
 * over it, and the workbench and terminal cover it. Both stay mounted while
 * hidden, so Mol* scenes and terminals survive closing them.
 */
function Overlays({ mountWorkbench }) {
  const view = useApp((state) => state.view)
  const projectId = useApp((state) => state.project?.id)
  const sidebarOpen = useApp((state) => state.sidebarOpen)
  const workbenchOpen = useApp((state) => state.workbenchOpen)
  const bottomOpen = useApp((state) => state.bottomOpen)
  const toggleSidebar = useApp((state) => state.toggleSidebar)
  const toggleWorkbench = useApp((state) => state.toggleWorkbench)
  const toggleBottom = useApp((state) => state.toggleBottom)
  const rightOpen = workbenchOpen || bottomOpen

  // Open panels would hide the conversation, so start with all of them closed
  // (before the first paint, so they do not flash open).
  useLayoutEffect(() => {
    toggleBottom(false)
  }, [toggleBottom])
  // A restored desktop layout should never cover the conversation on a phone.
  useLayoutEffect(() => {
    toggleSidebar(false)
    toggleWorkbench(false)
  }, [view, projectId, toggleSidebar, toggleWorkbench])

  useEffect(() => {
    if (!sidebarOpen && !rightOpen) return undefined
    const onKeyDown = (event) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      // Leave Escape to the terminal, dialogs, and menus.
      if (event.target instanceof Element && event.target.closest('.xterm, [role="dialog"], [role="menu"]')) return
      if (sidebarOpen) {
        toggleSidebar(false)
      } else {
        toggleWorkbench(false)
        toggleBottom(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [sidebarOpen, rightOpen, toggleSidebar, toggleWorkbench, toggleBottom])

  return (
    <div className="relative h-full min-w-0 flex-1">
      <MainColumn />
      <div className={cx('fixed inset-0 z-40 flex flex-col bg-canvas', !rightOpen && 'invisible')} inert={!rightOpen}>
        <div ref={mountWorkbench} className={cx('min-h-0', !workbenchOpen ? 'hidden' : bottomOpen ? 'flex-[64]' : 'flex-1')} />
        <div className={cx('min-h-0', !bottomOpen ? 'hidden' : workbenchOpen ? 'flex-[36] border-t border-line' : 'flex-1')}>
          <RightColumn.Bottom />
        </div>
      </div>
      <div
        className={cx('fixed inset-0 z-50 transition-[visibility] duration-200 motion-reduce:transition-none', !sidebarOpen && 'invisible')}
        inert={!sidebarOpen}
      >
        <div
          aria-hidden
          onClick={() => toggleSidebar(false)}
          className={cx('absolute inset-0 bg-overlay transition-opacity duration-200 motion-reduce:transition-none', sidebarOpen ? 'opacity-100' : 'opacity-0')}
        />
        <div
          className={cx(
            'absolute inset-y-0 left-0 w-[min(300px,85vw)] bg-sidebar shadow-dialog transition-transform duration-200 motion-reduce:transition-none',
            sidebarOpen ? 'translate-x-0' : '-translate-x-full',
          )}
        >
          <Sidebar />
        </div>
      </div>
    </div>
  )
}
