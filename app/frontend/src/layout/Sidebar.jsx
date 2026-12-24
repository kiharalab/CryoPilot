// Left sidebar: project switcher, new session, the project's sessions, and
// settings with the connection status of each service.
import { useEffect, useMemo, useState } from 'react'
import {
  Archive,
  ArchiveRestore,
  Atom,
  Pin,
  PinOff,
  Search,
  ChevronsUpDown,
  Download,
  FolderPlus,
  MoreHorizontal,
  PanelLeftClose,
  Pencil,
  Plus,
  Settings,
  Trash2,
  Waypoints,
} from 'lucide-react'
import { api } from '../lib/api'
import { cx } from '../lib/cx'
import { formatRelative, isActiveState, sessionState, stateLabel, toDate } from '../lib/format'
import { modKeyLabel } from '../lib/platform'
import { useApp } from '../store/app'
import { ConfirmDialog, IconButton, Kbd, Menu, MenuContent, MenuItem, MenuLabel, MenuSeparator, MenuTrigger, StatusDot, Tip } from '../components/ui'
import { CreateProjectDialog } from '../features/project/CreateProjectDialog'
import { ImportSessionDialog } from '../features/project/ImportSessionDialog'
import { SERVICE_NAMES, defaultModelServices } from '../features/setup/services'
import { Wordmark } from './Brand'

export const SESSION_ICONS = { reconstruction: Waypoints, modeling: Atom }

/** Each service the agents use, and whether CryoPilot can use it now. */
function serviceStatus(setup) {
  return [
    ...defaultModelServices(setup.defaults).map((service) => ({ label: SERVICE_NAMES[service], ok: Boolean(setup[service]?.configured) })),
    ...(setup.platform?.reconstruction_supported ? [{ label: 'CryoSPARC', ok: Boolean(setup.cryosparc?.password_set) }] : []),
    setup.cryozeta?.mode === 'local' || setup.cryozeta?.mode === 'remote'
      ? {
          label: setup.cryozeta.mode === 'local' ? 'CryoZeta on this computer' : 'CryoZeta over SSH',
          ok: Boolean(setup.cryozeta?.ready),
          okText: 'ready',
          offText: 'not ready',
          section: 'modeling',
        }
      : { label: 'CryoZeta', ok: Boolean(setup.cryozeta?.ready) },
  ]
}

function grouped(sessions, prefs) {
  const groups = { Working: [], 'Needs attention': [], Pinned: [], Recent: [], Archived: [] }
  for (const session of sessions) {
    const state = sessionState(session)
    const { pinned, archived } = prefs[session.id] || {}
    if (isActiveState(state)) groups.Working.push(session)
    else if (state === 'paused') groups['Needs attention'].push(session)
    else if (archived) groups.Archived.push(session)
    else if (['error', 'failed'].includes(state)) groups['Needs attention'].push(session)
    else groups[pinned ? 'Pinned' : 'Recent'].push(session)
  }
  return Object.entries(groups).filter(([, items]) => items.length)
}

/** How often the sidebar checks on sessions that are not open. */
const SESSIONS_POLL_MS = 15000

export function Sidebar() {
  const project = useApp((state) => state.project)
  const projects = useApp((state) => state.projects)
  const selectProject = useApp((state) => state.selectProject)
  const view = useApp((state) => state.view)
  const navigate = useApp((state) => state.navigate)
  const openSession = useApp((state) => state.openSession)
  const toggleSidebar = useApp((state) => state.toggleSidebar)
  const visible = useApp((state) => state.sidebarOpen)
  const openSettings = useApp((state) => state.openSettings)
  const setup = useApp((state) => state.setup)
  const toast = useApp((state) => state.toast)
  const [createOpen, setCreateOpen] = useState(false)
  const [importOpen, setImportOpen] = useState(false)

  const projectId = project?.id
  useEffect(() => {
    if (!projectId) return undefined
    const check = () => {
      if (!document.hidden) useApp.getState().refreshSessions().catch(() => {})
    }
    const timer = window.setInterval(check, SESSIONS_POLL_MS)
    document.addEventListener('visibilitychange', check)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', check)
    }
  }, [projectId])

  const sessions = useMemo(
    () =>
      [...(project?.sessions || [])].sort(
        (a, b) => (toDate(b.updated_at || b.created_at)?.getTime() ?? 0) - (toDate(a.updated_at || a.created_at)?.getTime() ?? 0),
      ),
    [project?.sessions],
  )
  const prefs = useApp((state) => state.sessionPrefs)
  const groups = useMemo(() => grouped(sessions, prefs), [sessions, prefs])
  const services = setup ? serviceStatus(setup) : []

  const switchProject = (projectId) => {
    selectProject(projectId).catch((err) => toast({ title: 'Could not open the project', description: err.message, tone: 'error' }))
  }

  return (
    <nav className="flex h-full min-w-0 flex-col" aria-label="Sessions" inert={!visible}>
      <div className="flex h-12 shrink-0 items-center justify-between px-3">
        <Wordmark className="text-[16px]" />
        <IconButton icon={PanelLeftClose} label="Hide sidebar" size="sm" onClick={() => toggleSidebar(false)} />
      </div>

      <div className="px-2">
        <Menu>
          <MenuTrigger asChild>
            <button
              type="button"
              className="flex h-9 w-full items-center gap-2 rounded-lg px-2.5 text-left text-sm hover:bg-hover data-[state=open]:bg-hover"
            >
              <span className="min-w-0 flex-1 truncate font-medium">{project?.title || 'No project'}</span>
              <ChevronsUpDown size={14} className="shrink-0 text-faint" />
            </button>
          </MenuTrigger>
          <MenuContent className="w-[248px]">
            {projects.length ? <MenuLabel>Projects</MenuLabel> : null}
            <div className="max-h-[320px] overflow-y-auto">
              {projects.map((entry) => (
                <MenuItem key={entry.id} onSelect={() => switchProject(entry.id)} checked={entry.id === project?.id}>
                  {entry.title}
                </MenuItem>
              ))}
            </div>
            {projects.length ? <MenuSeparator /> : null}
            <MenuItem icon={FolderPlus} onSelect={() => setCreateOpen(true)}>
              New project
            </MenuItem>
            <MenuItem icon={Download} disabled={!project} onSelect={() => setImportOpen(true)}>
              Import a terminal session
            </MenuItem>
          </MenuContent>
        </Menu>

        <button
          type="button"
          disabled={!project}
          onClick={() => navigate({ name: 'home' })}
          className={cx(
            'mt-1 flex h-9 w-full items-center gap-2.5 rounded-lg px-2.5 text-sm transition-colors disabled:opacity-40',
            view.name === 'home' || view.name.startsWith('new-') ? 'bg-hover text-fg' : 'text-fg hover:bg-hover',
          )}
        >
          <Plus size={16} strokeWidth={1.75} className="text-muted" />
          <span className="flex-1 text-left">New session</span>
          <span className="hidden items-center gap-0.5 sm:flex">
            <Kbd>{modKeyLabel}</Kbd>
            <Kbd>K</Kbd>
          </span>
        </button>
        <button
          type="button"
          onClick={() => useApp.setState({ quickOpen: true })}
          className="flex h-9 w-full items-center gap-2.5 rounded-lg px-2.5 text-sm text-muted hover:bg-hover hover:text-fg"
        >
          <Search size={16} strokeWidth={1.75} />
          <span className="flex-1 text-left">Quick Open</span>
          <span className="hidden items-center gap-0.5 sm:flex"><Kbd>{modKeyLabel}</Kbd><Kbd>P</Kbd></span>
        </button>
      </div>

      <div className="mt-3 min-h-0 flex-1 overflow-y-auto px-2 pb-3">
        {project && !sessions.length ? (
          <p className="px-2.5 py-2 text-sm text-faint">Sessions you start appear here.</p>
        ) : null}
        {groups.map(([label, items]) => {
          const rows = items.map((session) => (
            <SessionRow key={session.id} session={session} prefs={prefs[session.id] || {}}
              selected={view.sessionId === session.id} onOpen={() => openSession(session.id)} />
          ))
          const heading = 'px-2.5 pb-1 text-xs font-medium text-faint'
          return label === 'Archived' ? (
            <details key={label}>
              <summary className={cx(heading, 'cursor-pointer hover:text-fg')}>Archived · {items.length}</summary>
              {rows}
            </details>
          ) : (
            <div key={label} className="mb-4">
              <p className={heading}>{label}</p>
              {rows}
            </div>
          )
        })}
      </div>

      <div className="shrink-0 border-t border-line p-2">
        {/* Opens where the first service that is not ready is set up (Accounts for sign-ins), which is what the dots show. */}
        <button
          type="button"
          onClick={() => openSettings(services.find((service) => !service.ok)?.section || (services.some((service) => !service.ok) ? 'accounts' : 'general'))}
          className="flex h-9 w-full items-center gap-2.5 rounded-lg px-2.5 text-sm text-fg hover:bg-hover"
        >
          <Settings size={16} strokeWidth={1.75} className="text-muted" />
          <span className="flex-1 text-left">Settings</span>
          <ConnectionDots services={services} />
        </button>
      </div>

      <CreateProjectDialog open={createOpen} onOpenChange={setCreateOpen} />
      <ImportSessionDialog open={importOpen} onOpenChange={setImportOpen} />
    </nav>
  )
}

function ConnectionDots({ services }) {
  if (!services.length) return null
  const summary = services.map((service) => `${service.label}: ${service.ok ? service.okText || 'signed in' : service.offText || 'not signed in'}`).join(', ')
  return (
    <Tip label={summary} side="top">
      <span className="flex items-center gap-1">
        {services.map((service) => (
          <span key={service.label} aria-hidden className={cx('h-1.5 w-1.5 rounded-full', service.ok ? 'bg-success' : 'bg-line-strong')} />
        ))}
        <span className="sr-only">{summary}</span>
      </span>
    </Tip>
  )
}

function SessionRow({ session, prefs, selected, onOpen }) {
  const update = (patch) => useApp.getState().setSessionPrefs(session.id, patch)
  const Icon = SESSION_ICONS[session.kind] || Waypoints
  const state = sessionState(session)
  const working = isActiveState(state)
  const patchSession = useApp((s) => s.patchSession)
  const removeSession = useApp((s) => s.removeSession)
  const toast = useApp((s) => s.toast)
  const [renaming, setRenaming] = useState(false)
  const [title, setTitle] = useState(session.title)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)

  const rename = async () => {
    setRenaming(false)
    const next = title.trim()
    if (!next || next === session.title) return setTitle(session.title)
    try {
      patchSession(await api.renameSession(session.id, next))
    } catch (err) {
      setTitle(session.title)
      toast({ title: 'Could not rename the session', description: err.message, tone: 'error' })
    }
  }

  const remove = async () => {
    setBusy(true)
    try {
      await api.deleteSession(session.id)
      removeSession(session.id)
      setConfirm(false)
    } catch (err) {
      toast({ title: 'Could not delete the session', description: err.message, tone: 'error' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div
      className={cx(
        'group relative flex h-8 items-center rounded-lg pr-1 text-sm transition-colors',
        selected ? 'bg-hover text-fg' : 'text-muted hover:bg-hover hover:text-fg',
      )}
    >
      {renaming ? (
        <input
          autoFocus
          value={title}
          onChange={(event) => setTitle(event.target.value)}
          onBlur={rename}
          onKeyDown={(event) => {
            if (event.key === 'Enter') rename()
            if (event.key === 'Escape') {
              setTitle(session.title)
              setRenaming(false)
            }
          }}
          className="mx-1 h-7 min-w-0 flex-1 rounded-md border border-accent bg-canvas px-2 text-sm text-fg outline-none"
        />
      ) : (
        <button type="button" onClick={onOpen} title={`${session.title} · ${stateLabel(state)}`} aria-current={selected || undefined} className="flex h-full min-w-0 flex-1 items-center gap-2.5 pl-2.5 text-left">
          <Icon size={15} strokeWidth={1.75} className="shrink-0 opacity-70" />
          <span className="min-w-0 flex-1 truncate">{session.title}</span>
          {prefs.unread && !selected && !working && <span className="size-1.5 shrink-0 rounded-full bg-accent" aria-label="Unread update" />}
          {working ? (
            <StatusDot state="running" className="mr-1" />
          ) : ['error', 'failed', 'paused'].includes(state) && !prefs.archived ? (
            <span className={cx('shrink-0 text-xs', state === 'paused' ? 'text-warning' : 'text-danger')}>{state === 'paused' ? 'Paused' : 'Failed'}</span>
          ) : (
            <span className="shrink-0 text-xs text-faint">{formatRelative(session.updated_at || session.created_at)}</span>
          )}
        </button>
      )}
      {!renaming ? (
        <Menu>
          <MenuTrigger asChild>
            <button
              type="button"
              aria-label="Session options"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-faint opacity-0 hover:bg-line hover:text-fg group-hover:opacity-100 data-[state=open]:opacity-100 focus-visible:opacity-100"
            >
              <MoreHorizontal size={15} />
            </button>
          </MenuTrigger>
          <MenuContent align="end" className="min-w-[160px]">
            <MenuItem icon={prefs.pinned ? PinOff : Pin} onSelect={() => update({ pinned: !prefs.pinned, archived: false })}>
              {prefs.pinned ? 'Unpin' : 'Pin'}
            </MenuItem>
            <MenuItem icon={prefs.archived ? ArchiveRestore : Archive} disabled={working || state === 'paused'}
              onSelect={() => update({ archived: !prefs.archived, pinned: false })}>
              {prefs.archived ? 'Restore' : 'Archive'}
            </MenuItem>
            <MenuItem
              icon={Pencil}
              onSelect={() => {
                setTitle(session.title)
                setRenaming(true)
              }}
            >
              Rename
            </MenuItem>
            <MenuSeparator />
            <MenuItem icon={Trash2} danger onSelect={() => setConfirm(true)}>
              Delete
            </MenuItem>
          </MenuContent>
        </Menu>
      ) : null}
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete this session?"
        description={
          session.kind === 'reconstruction'
            ? 'The conversation is removed from CryoPilot. The CryoSPARC project and its jobs stay as they are.'
            : 'The conversation is removed from CryoPilot. Files in the modeling workspace stay as they are.'
        }
        busy={busy}
        onConfirm={remove}
      />
    </div>
  )
}

