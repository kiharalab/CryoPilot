// Live view of one session: its transcript and agent status. Loads history over REST, then follows the SSE feed
// from where the history ended. Status changes are merged into the store so
// the sidebar and the header follow along.
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { isActiveState } from '../lib/format'
import { useApp } from '../store/app'
import { mergeById, removeById } from './eventList'
import { answerSnapshot, receiveState, refreshState } from '../features/workbench/store'

/** The trace endpoint returns at most this many reconstruction items per call. */
const TRACE_PAGE = 5000
/** Sub-agent metadata is not streamed; it is polled while the agent works. */
const RECURSIVE_POLL_MS = 8000
/** After this many dropped connections in a row, ask the server why over REST. */
const PROBE_AFTER_FAILURES = 3

function statusFromRuntime(runtime) {
  return {
    state: runtime?.state || 'stopped',
    detail: runtime?.detail || '',
    running: Boolean(runtime?.running),
  }
}

/**
 * Returns {status, items, events, recursiveCalls, loading, error,
 * agentError, lastTurn, activeSince, connected, removedMessage, inboxVersion, sideChatsVersion, refresh, reload}.
 *   items/recursiveCalls  reconstruction transcript (trace.py nodes)
 *   events                modeling events
 *   removedMessage        {id, text} of the last user message the server took back
 *                         because the agent never received it, or null
 *   error                 the history could not be loaded
 *   agentError            an error the agent reported on the live feed
 *   activeSince           ms timestamp when this view saw the agent start working; a pause keeps it
 *   resumedAt             ms timestamp when a pause at the spending limit last ended
 *   connected             the live feed is up; while it is down, status may be out of date
 *   inboxVersion          changes when the queue or the agent's question may have changed
 *   sideChatsVersion      changes when the side chats may have changed
 */
export function useSessionStream(session) {
  const sessionId = session?.id
  const kind = session?.kind
  const [status, setStatus] = useState(() => statusFromRuntime(session?.runtime))
  const [items, setItems] = useState([])
  const [events, setEvents] = useState([])
  const [removedMessage, setRemovedMessage] = useState(null)
  const [recursiveCalls, setRecursiveCalls] = useState([])
  const [loading, setLoading] = useState(Boolean(sessionId))
  const [error, setError] = useState('')
  const [agentError, setAgentError] = useState('')
  const [lastTurn, setLastTurn] = useState(null)
  const [activeSince, setActiveSince] = useState(null)
  const [connected, setConnected] = useState(true)
  const [resumedAt, setResumedAt] = useState(null)
  const [attempt, setAttempt] = useState(0)
  // Bumped when the server says the inbox (queue, question) or the side chats changed, and on every
  // reconnect, since a change announced while the feed was down is lost. Readers refetch on a change.
  const [inboxVersion, setInboxVersion] = useState(0)
  const [sideChatsVersion, setSideChatsVersion] = useState(0)

  const cursorRef = useRef(0)
  // The events as last set, so a removal can see a record that arrived in the same tick.
  const eventsRef = useRef([])
  // Ids the server took back: a catch-up request answered before the removal must not bring them back.
  const removedRef = useRef(new Set())
  const updateEvents = useCallback((change) => {
    const next = change(eventsRef.current)
    if (next === eventsRef.current) return
    eventsRef.current = next
    setEvents(next)
  }, [])
  // null until the first status event: a snapshot of a turn already under
  // way does not tell when that turn started.
  const activeRef = useRef(null)
  const pausedRef = useRef(false)

  const applyTrace = useCallback((trace) => {
    if (trace.kind === 'modeling') {
      updateEvents((current) => mergeById(current, trace.events, removedRef.current))
    } else {
      setItems((current) => mergeById(current, trace.items))
      if (trace.recursive_calls) setRecursiveCalls(trace.recursive_calls)
    }
    if (trace.cursor) cursorRef.current = Math.max(cursorRef.current, trace.cursor)
  }, [updateEvents])

  const refreshTail = useCallback(async () => {
    if (!sessionId) return
    try {
      applyTrace(await api.trace(sessionId, cursorRef.current))
    } catch {
      // transient; the live feed or the next refresh catches up
    }
  }, [sessionId, applyTrace])

  useEffect(() => {
    if (!sessionId) {
      setLoading(false)
      return undefined
    }
    let cancelled = false
    let source = null
    let retryTimer = 0
    let failures = 0
    cursorRef.current = 0
    activeRef.current = null
    setItems([])
    eventsRef.current = []
    removedRef.current = new Set()
    setEvents([])
    setRemovedMessage(null)
    setRecursiveCalls([])
    setError('')
    setAgentError('')
    setConnected(true)
    setLoading(true)

    const onStatus = (event) => {
      const next = { state: event.state || 'stopped', detail: event.detail || '', running: Boolean(event.running) }
      const active = next.running && isActiveState(next.state)
      // A pause at the spending limit holds the turn; it does not end it.
      const inTurn = active || (next.running && next.state === 'paused')
      if (inTurn && activeRef.current === false) setActiveSince(Date.now())
      if (!inTurn) setActiveSince(null)
      if (active) setAgentError('')
      if (active && pausedRef.current) setResumedAt(Date.now())
      pausedRef.current = next.running && next.state === 'paused'
      activeRef.current = inTurn
      setStatus(next)
      // "stopped" only says no process is attached; keep the session's own
      // last state (completed, error, ...) as its status.
      useApp.getState().patchSession({
        id: sessionId,
        ...(next.state && next.state !== 'stopped' ? { status: next.state } : {}),
        runtime: { running: next.running, state: next.state, detail: next.detail },
      })
    }

    const handle = (message) => {
      let event
      try {
        event = JSON.parse(message.data)
      } catch {
        return
      }
      switch (event.type) {
        case 'status':
          onStatus(event)
          break
        case 'trace':
          setItems((current) => mergeById(current, event.items || []))
          if (event.cursor) cursorRef.current = Math.max(cursorRef.current, event.cursor)
          break
        case 'event': {
          const record = event.event
          if (!record) break
          updateEvents((current) => mergeById(current, [record], removedRef.current))
          if (record.id) cursorRef.current = Math.max(cursorRef.current, record.id)
          break
        }
        case 'event_removed': {
          // A message the agent never received: the server deleted it, so the transcript drops it too.
          const id = Number(event.event_id)
          if (!id) break
          removedRef.current.add(id)
          const { list, removed } = removeById(eventsRef.current, id)
          updateEvents(() => list)
          // A recovered delivery is already actionable in the queue. Putting
          // it back in the editor as well invites sending the same work twice.
          if (removed?.kind === 'user') setRemovedMessage({ id, text: event.requeued ? '' : String(removed.payload?.text || '') })
          break
        }
        case 'turn_end':
          setLastTurn({ outcome: event.outcome, at: Date.now() })
          break
        case 'deleted':
          source?.close()
          useApp.getState().removeSession(sessionId)
          break
        case 'session':
          if (event.session) useApp.getState().patchSession(event.session)
          break
        case 'usage':
          useApp.getState().patchSession({ id: sessionId, usage: event.usage })
          break
        case 'error':
          setAgentError(event.message || 'The agent reported an error.')
          break
        case 'workbench':
          receiveState(sessionId, event.state, event.origin)
          break
        case 'snapshot_request':
          answerSnapshot(sessionId, event.id)
          break
        case 'inbox':
          setInboxVersion((value) => value + 1)
          break
        case 'side_chats':
          setSideChatsVersion((value) => value + 1)
          break
        default:
          break
      }
    }

    // EventSource would reconnect with the cursor it was opened with and
    // replay everything since; reopen it from the current cursor instead.
    const connect = () => {
      if (cancelled) return
      source = new EventSource(api.eventsUrl(sessionId, cursorRef.current))
      source.onmessage = handle
      source.onopen = () => {
        failures = 0
        setConnected(true)
        refreshTail()
        refreshState(sessionId)
        setInboxVersion((value) => value + 1)
        setSideChatsVersion((value) => value + 1)
      }
      source.onerror = () => {
        source?.close()
        source = null
        if (cancelled) return
        failures += 1
        setConnected(false)
        const retry = () => {
          if (!cancelled) retryTimer = window.setTimeout(connect, Math.min(10_000, 1000 * 2 ** Math.min(failures - 1, 4)))
        }
        if (failures < PROBE_AFTER_FAILURES) {
          retry()
          return
        }
        // EventSource does not expose the status code. A REST request does:
        // a 401 there sends the user back to the access gate, and a 404 means
        // the session was deleted, so there is nothing left to follow.
        api.session(sessionId).then(retry, (err) => {
          if (cancelled) return
          if (err.status === 404) setError('This session no longer exists.')
          else retry()
        })
      }
    }

    const loadHistory = async () => {
      let after = 0
      for (;;) {
        const trace = await api.trace(sessionId, after)
        if (cancelled) return
        applyTrace(trace)
        const page = trace.kind === 'modeling' ? trace.events : trace.items
        if (trace.kind === 'modeling' || page.length < TRACE_PAGE || !trace.cursor || trace.cursor <= after) return
        after = trace.cursor
      }
    }

    loadHistory()
      .then(() => {
        if (cancelled) return
        setLoading(false)
        connect()
      })
      .catch((err) => {
        if (cancelled) return
        setError(err.message || 'The transcript could not be loaded.')
        setLoading(false)
      })

    return () => {
      cancelled = true
      window.clearTimeout(retryTimer)
      source?.close()
    }
  }, [sessionId, attempt, applyTrace, refreshTail, updateEvents])

  // Sub-agent metadata is not streamed; poll it while the agent works. The
  // refresh on turn_end picks up the final state.
  const working = status.running && isActiveState(status.state)
  useEffect(() => {
    if (!sessionId || kind !== 'reconstruction' || !working) return undefined
    const timer = window.setInterval(refreshTail, RECURSIVE_POLL_MS)
    return () => window.clearInterval(timer)
  }, [sessionId, kind, working, refreshTail])

  useEffect(() => {
    if (lastTurn) refreshTail()
  }, [lastTurn, refreshTail])

  const reload = useCallback(() => setAttempt((value) => value + 1), [])

  return {
    status,
    items,
    events,
    recursiveCalls,
    loading,
    error,
    agentError,
    lastTurn,
    activeSince,
    resumedAt,
    connected,
    removedMessage,
    inboxVersion,
    sideChatsVersion,
    refresh: refreshTail,
    reload,
  }
}
