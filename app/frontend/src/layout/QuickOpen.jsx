import { useEffect, useRef, useState } from 'react'
import { FileText, Folder, Layers, Plus, Search, Settings, SquareTerminal } from 'lucide-react'
import { Dialog, DialogContent, Kbd } from '../components/ui'
import { openProjectFile } from '../features/files/openProjectFile'
import { api } from '../lib/api'
import { cx } from '../lib/cx'
import { useApp } from '../store/app'
import { SESSION_ICONS } from './Sidebar'
import { TOOLS } from './RightColumn'

export function QuickOpen({ compact }) {
  const open = useApp((s) => s.quickOpen)
  return (
    <Dialog open={open} onOpenChange={(quickOpen) => useApp.setState({ quickOpen })}>
      {open && <SearchBox compact={compact} />}
    </Dialog>
  )
}

function SearchBox({ compact }) {
  const project = useApp((s) => s.project)
  const projects = useApp((s) => s.projects)
  const prefs = useApp((s) => s.sessionPrefs)
  const input = useRef(null)
  const [text, setText] = useState('')
  const [index, setIndex] = useState(0)
  const [results, setResults] = useState(null)
  const q = text.trim().toLowerCase()
  const projectId = project?.id

  useEffect(() => {
    if (!projectId || !q) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const data = await api.searchFiles(projectId, q, controller.signal)
        if (!controller.signal.aborted) setResults({ q, files: data.files })
      } catch {
        if (!controller.signal.aborted) setResults({ q, error: true })
      }
    }, 200)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [projectId, q])

  const app = useApp.getState()
  const rows = []
  const add = (icon, title, detail, run) => rows.push({ icon, title, detail, run })
  const matches = (value) => value.toLowerCase().includes(q)
  const sessions = project?.sessions || []
  const job = /^j\d+$/.test(q) && q.toUpperCase()
  for (const session of sessions) {
    if (job && session.kind === 'reconstruction') {
      add(Layers, `Find ${job}`, session.title, () => app.openJob(session.id, job))
    }
    const archived = prefs[session.id]?.archived
    if ((!archived || q) && matches(session.title) && (q || rows.length < 5)) {
      add(SESSION_ICONS[session.kind], session.title, archived ? 'Archived' : 'Session', () => app.openSession(session.id))
    }
  }
  for (const p of projects) {
    if (p.id !== projectId && matches(p.title)) add(Folder, p.title, 'Project', () => app.selectProject(p.id))
  }
  const found = q && results?.q === q ? results : null
  for (const file of found?.files || []) {
    add(FileText, file.name, file.root + '/' + file.path, () => openProjectFile(projectId, file))
  }
  for (const [value, { icon, label }] of Object.entries(TOOLS)) {
    if (matches(label)) add(icon, label, 'Workbench', () => app.setWorkbenchTab(value))
  }
  if (matches('New session')) add(Plus, 'New session', 'Command', () => app.navigate({ name: 'home' }))
  if (matches('Terminal')) add(SquareTerminal, 'Terminal', 'Command', () => app.setBottomTab('terminal'))
  if (matches('Settings')) add(Settings, 'Settings', 'Command', () => app.openSettings())

  const active = Math.min(index, rows.length - 1)
  useEffect(() => {
    document.getElementById('match-' + active)?.scrollIntoView({ block: 'nearest' })
  }, [active])

  const choose = async (row) => {
    if (!row) return
    useApp.setState({ quickOpen: false, ...(compact && { sidebarOpen: false }) })
    try {
      await row.run()
    } catch (err) {
      app.toast({ title: 'Could not open ' + row.title, description: err.message, tone: 'error' })
    }
  }
  const onKey = (event) => {
    if (event.nativeEvent.isComposing || !rows.length) return
    if (event.key === 'Enter') choose(rows[active])
    else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
      setIndex((active + (event.key === 'ArrowDown' ? 1 : -1) + rows.length) % rows.length)
    } else return
    event.preventDefault()
  }

  return (
    <DialogContent title="Quick Open" hideTitle width="max-w-xl" style={{ top: 'min(16vh, 140px)', translate: '-50% 0' }}
      onOpenAutoFocus={(e) => { e.preventDefault(); input.current.focus() }}>
      <div className="flex items-center gap-3 border-b border-line px-4">
        <Search size={17} className="shrink-0 text-muted" />
        <input ref={input} type="text" role="combobox" aria-label="Quick Open" aria-controls="quick-results"
          aria-expanded="true" aria-activedescendant={active >= 0 ? 'match-' + active : undefined}
          placeholder="Search sessions, files, jobs and commands" value={text} onKeyDown={onKey}
          onChange={(e) => { setText(e.target.value); setIndex(0) }}
          className="h-12 min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-faint" />
        <button type="button" aria-label="Close Quick Open" onClick={() => useApp.setState({ quickOpen: false })}><Kbd>Esc</Kbd></button>
      </div>
      <div role="listbox" id="quick-results" className="max-h-[min(46vh,390px)] overflow-y-auto p-1.5">
        {rows.map(({ icon: Icon, title, detail }, i) => (
          <button key={i} id={'match-' + i} type="button" role="option" tabIndex={-1} aria-selected={i === active}
            className={cx('flex h-9 w-full items-center gap-2.5 rounded-lg px-2.5 text-left text-sm', i === active && 'bg-hover')}
            onPointerMove={() => setIndex(i)} onClick={() => choose(rows[i])}>
            <Icon size={15} className="shrink-0 text-muted" />
            <span className="min-w-0 flex-1 truncate" title={title}>{title}</span>
            <span className="max-w-[48%] truncate text-xs text-muted" title={detail}>{detail}</span>
          </button>
        ))}
        {!rows.length && <p className="p-6 text-center text-sm text-muted">{q && projectId && !found ? 'Searching…' : 'No matches'}</p>}
      </div>
      <div className="flex gap-3 border-t border-line px-4 py-2 text-xs text-muted">
        <span className="min-w-0 flex-1 truncate">{found?.error ? 'File search unavailable' : project?.title}</span>
        <span>↑ ↓ Navigate</span><span>↵ Open</span>
      </div>
    </DialogContent>
  )
}
