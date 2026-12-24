import { TABS } from './state.js'

// Only a selected tool is shared with the agent. The ordered tabs, including
// file previews, belong to this browser.
export function initialTabs(value = 'viewer') {
  return { workbenchTabs: [{ value }], workbenchTab: value }
}

export function fileTabId(file) {
  return `file:${file.root}:${file.path}`
}

export function openTab(state, value, file) {
  const { workbenchTabs } = state
  const existing = workbenchTabs.find((tab) => tab.value === value)
  if (!existing && !file && !TABS.includes(value)) return state
  let tabs = workbenchTabs
  if (!existing) tabs = [...tabs, file ? { value, file } : { value }]
  else if (existing.unread) tabs = tabs.map((tab) => tab === existing ? { ...tab, unread: false } : tab)
  return {
    workbenchTabs: tabs,
    workbenchTab: value,
    workbenchOpen: true,
    ...(!existing && state.closedTabs?.length && { closedTabs: state.closedTabs.filter((t) => t.value !== value) }),
  }
}

export function closeTab(state, value, discard = false) {
  const index = state.workbenchTabs.findIndex((tab) => tab.value === value)
  if (index < 0 || (!discard && state.workbenchTabs[index].pinned)) return state
  const history = (state.closedTabs || []).filter((tab) => tab.value !== value)
  const closedTabs = discard ? history : [state.workbenchTabs[index], ...history].slice(0, 12)
  const workbenchTabs = state.workbenchTabs.filter((tab) => tab.value !== value)
  const neighbor = workbenchTabs[index] || workbenchTabs[index - 1]
  return {
    workbenchTabs,
    closedTabs,
    workbenchTab: state.workbenchTab === value ? neighbor?.value ?? null : state.workbenchTab,
    workbenchOpen: state.workbenchOpen && workbenchTabs.length > 0,
    ...(value === 'daq' ? { daqFocusPath: null } : {}),
  }
}

export function toggleTabs(state, open = !state.workbenchOpen) {
  if (open && state.workbenchTab) return openTab(state, state.workbenchTab)
  return { workbenchOpen: open, ...(open && !state.workbenchTabs.length ? initialTabs() : {}) }
}

export function notifyTab(state, value) {
  if (state.workbenchOpen && state.workbenchTab === value) return state
  const { workbenchTabs, closedTabs = state.closedTabs } = openTab(state, value)
  return { closedTabs, workbenchTabs: workbenchTabs.map((tab) => tab.value === value ? { ...tab, unread: true } : tab) }
}

export function reopenTab(state) {
  const [tab, ...closedTabs] = state.closedTabs
  return tab ? { ...openTab(state, tab.value, tab.file), closedTabs } : state
}

export function pinTab(state, value) {
  const tabs = state.workbenchTabs.map((tab) => tab.value === value ? { ...tab, pinned: !tab.pinned } : tab)
  return { workbenchTabs: tabs.sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned)) }
}

export function moveTab(state, from, to) {
  const tabs = [...state.workbenchTabs]
  const start = tabs.findIndex((t) => t.value === from)
  const end = tabs.findIndex((t) => t.value === to)
  if (start < 0 || end < 0 || start === end || !!tabs[start].pinned !== !!tabs[end].pinned) return state
  tabs.splice(end, 0, ...tabs.splice(start, 1))
  return { workbenchTabs: tabs }
}

// Only tab identity and order are local. Viewer content is always restored from the session.
export function savedLayout(data) {
  const tabs = data?.workbenchTabs
  if (!Array.isArray(tabs) || !tabs.every((tab) => {
    if (tab?.file) return typeof tab.file.path === 'string' && typeof tab.file.root === 'string' && tab.value === fileTabId(tab.file)
    return TABS.includes(tab?.value)
  })) return null
  const selected = tabs.find((t) => t.value === data.workbenchTab) || tabs[0]
  return { workbenchTabs: tabs, workbenchTab: selected?.value ?? null, workbenchOpen: !!selected && !!data.workbenchOpen }
}
