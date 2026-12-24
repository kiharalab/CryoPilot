// The workbench and the terminal can be hidden independently.
import { Box, Dna, FileText, Files, FlaskConical, Layers, PanelRightClose, Pin, PinOff, Plus, RotateCcw, Radio, Rows3, ScrollText, SquareTerminal, Workflow, X } from 'lucide-react'
import { useApp } from '../store/app'
import { IconButton, Menu, MenuContent, MenuItem, MenuSeparator, MenuTrigger, TabStrip } from '../components/ui'
import { TABS } from '../features/workbench/state'
import { cx } from '../lib/cx'
import { basename } from '../lib/format'
import { ViewerPanel } from '../features/viewer/ViewerPanel'
import { MapsPanel } from '../features/maps/MapsPanel'
import { WorkflowPanel } from '../features/workflow/WorkflowPanel'
import { DaqPanel } from '../features/daq/DaqPanel'
import { FilesPanel } from '../features/files/FilesPanel'
import { SequencePanel } from '../features/sequences/SequencePanel'
import { MsaPanel } from '../features/sequences/MsaPanel'
import { FilePreview } from '../features/files/FilePreview'
import { TerminalPanel } from '../features/terminal/TerminalPanel'
import { LogsPanel } from '../features/logs/LogsPanel'

export const TOOLS = {
  viewer: { label: 'Viewer', icon: Box, Panel: ViewerPanel },
  maps: { label: 'Maps', icon: Layers, Panel: MapsPanel },
  workflow: { label: 'Workflow', icon: Workflow, Panel: WorkflowPanel },
  daq: { label: 'DAQ', icon: FlaskConical, Panel: DaqPanel },
  sequence: { label: 'Sequence', icon: Dna, Panel: SequencePanel },
  msa: { label: 'MSA', icon: Rows3, Panel: MsaPanel },
  files: { label: 'Files', icon: Files, Panel: FilesPanel },
}

function TabMenu({ tabs, selected, onSelect }) {
  const follow = useApp((state) => state.followAgent)
  const canReopen = useApp((state) => !!state.closedTabs.length)
  const current = tabs.find((tab) => tab.value === selected)
  const previews = tabs.filter((tab) => tab.file)
  return (
    <Menu>
      <MenuTrigger asChild>
        <IconButton icon={Plus} label="Open tab" size="sm" tooltip={false} title="Open tab" className="data-[state=open]:bg-hover" />
      </MenuTrigger>
      <MenuContent className="max-h-[var(--radix-dropdown-menu-content-available-height)] w-56 overflow-y-auto" aria-label="Open tab">
        {TABS.map((value) => (
          <MenuItem key={value} icon={TOOLS[value].icon} checked={value === selected} onSelect={() => onSelect(value)}>
            {TOOLS[value].label}
          </MenuItem>
        ))}
        {previews.length > 0 && <MenuSeparator />}
        {previews.map(({ value, label, title }) => (
          <MenuItem key={value} icon={FileText} title={title} checked={value === selected} onSelect={() => onSelect(value)}>
            {label}
          </MenuItem>
        ))}
        <MenuSeparator />
        {current && <MenuItem icon={current.pinned ? PinOff : Pin} onSelect={() => useApp.getState().pinWorkbenchTab(selected)}>
          {current.pinned ? 'Unpin tab' : 'Pin tab'}
        </MenuItem>}
        <MenuItem icon={RotateCcw} disabled={!canReopen} onSelect={() => useApp.getState().reopenWorkbenchTab()}>Reopen closed tab</MenuItem>
        <MenuItem icon={Radio} checked={follow} onSelect={() => useApp.getState().setFollowAgent(!follow)}>Follow agent</MenuItem>
      </MenuContent>
    </Menu>
  )
}

function Workbench() {
  const scope = useApp((state) => `${state.projectId}:${state.view.sessionId || 'home'}`)
  const open = useApp((state) => state.workbenchOpen)
  const selected = useApp((state) => state.workbenchTab)
  const entries = useApp((state) => state.workbenchTabs)
  const setTab = useApp((state) => state.setWorkbenchTab)
  const closeTab = useApp((state) => state.closeWorkbenchTab)
  const toggleWorkbench = useApp((state) => state.toggleWorkbench)

  const focusToggle = () => document.getElementById('workbench-toggle')?.focus({ preventScroll: true })
  const tabs = entries.map(({ value, file, pinned, unread }) => ({
    value, pinned, unread,
    ...(file ? { file, label: file.name || basename(file.path), title: file.path, icon: FileText, Panel: FilePreview } : TOOLS[value]),
    onClose: pinned ? null : () => {
      closeTab(value)
      if (entries.length === 1) focusToggle()
    },
  }))
  const viewing = open && selected === 'viewer'

  return (
    <section id="workbench-panel" className="flex h-full min-h-0 flex-col bg-canvas" aria-label="Workbench" aria-hidden={!open} inert={!open}>
      <TabStrip
        label="Workbench"
        tabs={tabs}
        value={selected}
        onChange={setTab}
        onMove={useApp.getState().moveWorkbenchTab}
        afterTabs={<TabMenu tabs={tabs} selected={selected} onSelect={setTab} />}
        trailing={
          <IconButton
            icon={PanelRightClose}
            label="Hide workbench"
            size="sm"
            onClick={() => {
              toggleWorkbench(false)
              focusToggle()
            }}
          />
        }
      />
      <div className="relative min-h-0 flex-1">
        {/* Mol* also serves background layer updates and snapshots when the Viewer tab is closed. */}
        <Pane value="viewer" label="Viewer" active={viewing}>
          <ViewerPanel key={scope} active={viewing} />
        </Pane>
        {tabs.map(({ value, Panel, file, label }) => {
          if (value === 'viewer') return null
          const active = open && selected === value
          return (
            <Pane key={`${scope}:${value}`} value={value} label={label} active={active}>
              <Panel active={active} file={file} />
            </Pane>
          )
        })}
      </div>
    </section>
  )
}

function Bottom() {
  const open = useApp((state) => state.bottomOpen)
  const tab = useApp((state) => state.bottomTab)
  const setTab = useApp((state) => state.setBottomTab)
  const toggleBottom = useApp((state) => state.toggleBottom)
  return (
    <section id="terminal-panel" inert={!open} className="flex h-full min-h-0 flex-col bg-canvas" aria-label="Terminal and logs" aria-hidden={!open} inert={!open}>
      <TabStrip
        label="Terminal and logs"
        tabs={[
          { value: 'terminal', label: 'Terminal', icon: SquareTerminal },
          { value: 'logs', label: 'Agent output', icon: ScrollText },
        ]}
        value={tab}
        onChange={setTab}
        trailing={<IconButton icon={X} label="Close panel" size="sm" onClick={() => toggleBottom(false)} />}
      />
      <div className="relative min-h-0 flex-1">
        <Pane value="terminal" label="Terminal" active={tab === 'terminal'}>
          <TerminalPanel active={tab === 'terminal'} />
        </Pane>
        <Pane value="logs" label="Agent output" active={tab === 'logs'}>
          <LogsPanel active={tab === 'logs'} />
        </Pane>
      </div>
    </section>
  )
}

function Pane({ active, value, label, children }) {
  return (
    <div
      id={`panel-${encodeURIComponent(value)}`}
      role="tabpanel"
      aria-label={label}
      inert={!active}
      className={cx('absolute inset-0 flex flex-col', !active && 'invisible pointer-events-none')}
    >
      {children}
    </div>
  )
}

export const RightColumn = { Workbench, Bottom }
