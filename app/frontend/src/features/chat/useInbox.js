// The session's inbox: messages waiting for the agent and the question it asked.
// Fetched when the live feed says it changed (`version`) and after an action. A delayed
// action response may predate an SSE update, so always read the current inbox.
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import { EMPTY_INBOX, normalizeInbox } from './conversation'

/** {inbox, refresh()} for one session. */
export function useInbox(sessionId, version, active) {
  const [inbox, setState] = useState(EMPTY_INBOX)
  // Every fetch takes a number. A fetch that returns
  // after something newer was applied is dropped, so it cannot bring back old state.
  const sequenceRef = useRef(0)

  const refresh = useCallback(async () => {
    if (!sessionId) return
    const sequence = ++sequenceRef.current
    try {
      const data = await api.inbox(sessionId)
      if (sequence === sequenceRef.current) setState(normalizeInbox(data))
    } catch {
      // An older server has no inbox, or the request failed: keep what is shown.
    }
  }, [sessionId])

  useEffect(() => {
    refresh()
  }, [refresh, version, active])

  return { inbox, refresh }
}
