// One conversation: the transcript of a reconstruction or modeling session,
// live while its agent works, with the message box underneath.
import { useEffect, useMemo, useRef, useState } from 'react'
import { MessageSquare, Play, SearchX } from 'lucide-react'
import { api } from '../../lib/api'
import { isActiveState, toDate } from '../../lib/format'
import { useApp, useCurrentSession } from '../../store/app'
import { Button, EmptyState, Skeleton } from '../../components/ui'
import { MarkdownLinkContext } from '../../components/Markdown'
import { isFileLink, openFileLink } from '../files/openProjectFile'
import { fileDestination } from '../files/links'
import { useSessionStream } from '../../hooks/useSessionStream'
import { CallsContext, ChatContext } from './context'
import { ChatComposer, SETUP_ACTIONS } from './ChatComposer'
import { LiveLine } from './LiveLine'
import { useMascot } from '../mascot/mood'
import { Notice, OutboxMessage } from './messages'
import { PausedCard } from './SpendingControl'
import { Transcript } from './Transcript'
import { useInbox } from './useInbox'
import { SetupNotice } from '../new/SetupNotice'
import { buildModelingBlocks, buildReconstructionBlocks, pendingStep, splitInputs, stabilize } from './transcriptModel'

const LINK_TITLES = {
  viewer: 'Open in the Viewer tab',
  sequence: 'Open in the Sequence tab',
  msa: 'Open in the MSA tab',
  'daq-or-preview': 'Open in the DAQ tab or as a table',
  preview: 'Open in a preview tab',
}

const COLUMN = 'mx-auto w-full max-w-[792px] px-4 sm:px-6'
/** The server's own words for a session it only shows (one made before CryoPilot 0.6.0). */
const VIEW_ONLY_TEXT =
  'This session was made with an earlier version of CryoPilot and can only be viewed. Start a new modeling session in this project to continue; it uses the same files.'
/** Harness statuses of a reconstruction whose last turn did not finish ('completed' waits for a message). */
const UNFINISHED = new Set(['initializing', 'running', 'interrupted', 'error'])

export default function SessionView({ sessionId }) {
  const stored = useCurrentSession()
  const [fetched, setFetched] = useState(null)
  const [missing, setMissing] = useState(null)
  const session = stored || fetched

  // Opened before the project list knew about it (a link, or a session
  // created elsewhere): fetch it and add it to the store.
  useEffect(() => {
    if (stored || fetched) return undefined
    let cancelled = false
    api
      .session(sessionId)
      .then((result) => {
        if (cancelled) return
        setFetched(result)
        const { projectId, patchSession, selectProject } = useApp.getState()
        if (result.project_id && result.project_id !== projectId) selectProject(result.project_id, { keepView: true }).catch(() => {})
        else patchSession(result)
      })
      .catch((err) => {
        if (!cancelled) setMissing(err.status === 404 ? 'This session no longer exists.' : err.message)
      })
    return () => {
      cancelled = true
    }
  }, [sessionId, stored, fetched])

  if (!session) {
    if (missing) {
      return (
        <EmptyState
          icon={SearchX}
          title="Session not found"
          action={
            <Button variant="secondary" onClick={() => useApp.getState().navigate({ name: 'home' })}>
              Start a new session
            </Button>
          }
        >
          {missing}
        </EmptyState>
      )
    }
    return <TranscriptSkeleton />
  }
  return <Conversation key={session.id} session={session} />
}

function TranscriptSkeleton() {
  return (
    <div className={`${COLUMN} flex flex-col gap-3 pt-10`} aria-busy="true" aria-label="Loading the conversation">
      <Skeleton className="ml-auto h-16 w-3/5 rounded-2xl" />
      <Skeleton className="mt-6 h-4 w-11/12" />
      <Skeleton className="h-4 w-4/5" />
      <Skeleton className="h-4 w-2/3" />
      <Skeleton className="mt-3 h-6 w-1/2" />
      <Skeleton className="h-6 w-2/5" />
    </div>
  )
}

/** A reconstruction stopped in the middle of a turn: start its agent again to finish that turn, no message needed. */
function ResumeLine({ sessionId, state }) {
  const openSettings = useApp((store) => store.openSettings)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  // Stays busy after the request: this line goes away once the agent reports
  // that it runs. An agent that fails straight away ends the wait.
  useEffect(() => {
    if (state === 'error') setBusy(false)
  }, [state])

  const resume = async () => {
    setBusy(true)
    setError(null)
    try {
      useApp.getState().patchSession(await api.startSession(sessionId))
    } catch (err) {
      setError({ message: err.message, setup: err.setup })
      setBusy(false)
    }
  }

  return (
    <div className="mt-3 flex flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <p className="text-sm text-muted">The agent stopped before it finished its turn.</p>
        <Button size="sm" variant="secondary" icon={Play} loading={busy} onClick={resume}>
          Resume
        </Button>
      </div>
      {error ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <p className="text-sm text-danger">{error.message}</p>
          {error.setup ? (
            <Button size="sm" variant="ghost" onClick={() => openSettings('accounts')}>
              {SETUP_ACTIONS[error.setup] || 'Open settings'}
            </Button>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

function Conversation({ session }) {
  const stream = useSessionStream(session)
  const projectSlug = useApp((state) => state.project?.slug)
  const toast = useApp((state) => state.toast)
  const reconstructionSupported = useApp((state) => state.setup?.platform?.reconstruction_supported)
  const transcriptRef = useRef(null)
  const composerRef = useRef(null)
  const cacheRef = useRef(new Map())
  const [outbox, setOutbox] = useState(null)
  const [stopping, setStopping] = useState(false)
  const [resumable, setResumable] = useState(false)

  const kind = session.kind
  const harnessId = session.harness_session_id
  const workspace = session.config?.workspace || (projectSlug ? `workspaces/${projectSlug}` : null)
  const { state, running, detail } = stream.status
  const active = running && isActiveState(state)
  const paused = running && state === 'paused'
  // Queued messages and the agent's open question; refetched when the feed says
  // they changed and when a turn starts or ends.
  const { inbox, refresh: refreshInbox } = useInbox(session.id, stream.inboxVersion, active || paused)

  // A reconstruction whose agent process went away mid-turn (a server restart,
  // a crash, or a restart for new credentials) finishes that turn when it
  // starts again. The stored session may predate the last turn, so ask the
  // server for the harness status each time the process stops.
  useEffect(() => {
    if (kind !== 'reconstruction' || !harnessId || running || reconstructionSupported === false) {
      setResumable(false)
      return undefined
    }
    let cancelled = false
    api
      .session(session.id)
      .then((fresh) => {
        if (cancelled) return
        useApp.getState().patchSession(fresh)
        setResumable(!fresh.runtime?.running && UNFINISHED.has(fresh.harness?.status))
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [kind, session.id, harnessId, running, state, reconstructionSupported])

  const built = useMemo(
    () =>
      kind === 'modeling'
        ? buildModelingBlocks(stream.events)
        : buildReconstructionBlocks(stream.items, { sessionId: session.id, calls: stream.recursiveCalls }),
    [kind, session.id, stream.events, stream.items, stream.recursiveCalls],
  )
  const blocks = useMemo(() => {
    const result = stabilize(built.blocks, cacheRef.current)
    cacheRef.current = result.cache
    return result.blocks
  }, [built])

  const chat = useMemo(
    () => ({ sessionId: session.id, projectId: session.project_id, kind, workspace, active, turnStart: toDate(built.lastUserAt)?.getTime() || 0 }),
    [session.id, session.project_id, kind, workspace, active, built.lastUserAt],
  )
  // Links to files in the agents' answers open in the app: models and maps in the viewer, and so on.
  const links = useMemo(
    () => ({
      claims: isFileLink,
      describe: (href) => LINK_TITLES[fileDestination(String(href).replace(/[?#].*$/, ''))],
      open: (href) => openFileLink(href, { projectId: session.project_id, workspace: kind === 'modeling' ? workspace : null }),
    }),
    [session.project_id, kind, workspace],
  )

  // The optimistic copy of a sent message leaves once the transcript has it,
  // or once the turn it started is over without recording it (it failed).
  useEffect(() => {
    if (!outbox) return
    if (built.userCount > outbox.baseline) setOutbox(null)
    else if (active && !outbox.started) setOutbox({ ...outbox, started: true })
    else if (outbox.started && !active) setOutbox(null)
  }, [outbox, built.userCount, active])

  // A message whose turn never visibly started (the agent failed at once) does not linger.
  useEffect(() => {
    if (!outbox || outbox.started) return undefined
    const timer = window.setTimeout(() => setOutbox((current) => (current && !current.started ? null : current)), 20_000)
    return () => window.clearTimeout(timer)
  }, [outbox])

  useEffect(() => {
    if (!active) setStopping(false)
  }, [active])

  // A message the agent never received was taken out of the transcript; give its text back to the composer.
  const removedMessage = stream.removedMessage
  useEffect(() => {
    if (!removedMessage) return
    setOutbox(null)
    const { text } = splitInputs(removedMessage.text)
    if (text) composerRef.current?.restore(text)
  }, [removedMessage])

  const onSent = ({ text, attachments, baseline }) => {
    setOutbox({ text, attachments, baseline, started: false })
    transcriptRef.current?.scrollToBottom()
  }

  const onStop = async () => {
    setStopping(true)
    try {
      await api.interrupt(session.id)
    } catch (err) {
      setStopping(false)
      toast({ title: 'Could not stop the agent', description: err.message, tone: 'error' })
    }
  }

  // The agent did not answer the stop request: end its process.
  const onForceStop = async () => {
    try {
      useApp.getState().patchSession(await api.stopSession(session.id))
    } catch (err) {
      toast({ title: 'Could not end the agent process', description: err.message, tone: 'error' })
    }
  }

  // When the current turn started: seen live, else the last message (or the
  // agent process starting, for a resumed turn nobody typed).
  const turnStart = useMemo(() => {
    if (stream.activeSince) return stream.activeSince
    const lastUser = toDate(built.lastUserAt)?.getTime() || 0
    const started = toDate(session.runtime?.started_at)?.getTime() || 0
    return Math.max(lastUser, started) || null
  }, [stream.activeSince, built.lastUserAt, session.runtime?.started_at])

  // When the transcript last moved: what "Waiting for the model" is measured from.
  const lastItemAt = kind === 'modeling' ? stream.events[stream.events.length - 1]?.created_at : stream.items[stream.items.length - 1]?.created_at
  // A pause is not time spent waiting for the model.
  const lastActivity = Math.max(toDate(lastItemAt)?.getTime() || 0, stream.resumedAt || 0) || null
  const lastBlock = blocks[blocks.length - 1]
  // The live status carries the error text; the stored session has it after a reload.
  const failure = active
    ? ''
    : stream.agentError || (state === 'error' && stream.status.detail) || (session.status === 'error' && session.last_error) || ''
  const showFailure = Boolean(failure) && !(lastBlock?.type === 'notice' && lastBlock.text === failure)
  const stopped = !active && !failure && (stream.lastTurn?.outcome === 'interrupted' || (!stream.lastTurn && session.status === 'interrupted'))

  // The end of a turn that this page watched, as the agent reported it: the mascot beside the
  // CryoPilot name smiles for a few seconds when the turn completed, and looks sad for a few
  // seconds when it failed. A session that had already ended when it was opened shows neither.
  const [ending, setEnding] = useState(null)
  useEffect(() => {
    const outcome = stream.lastTurn?.outcome
    if (outcome !== 'completed' && outcome !== 'error') {
      setEnding(null)
      return undefined
    }
    setEnding(outcome)
    const timer = window.setTimeout(() => setEnding(null), outcome === 'completed' ? 6000 : 8000)
    return () => window.clearTimeout(timer)
  }, [stream.lastTurn])
  const farewell = active || paused ? null : ending === 'completed' && !failure ? 'completed' : ending === 'error' && failure ? 'error' : null
  const setFarewell = useMascot((store) => store.setFarewell)
  useEffect(() => setFarewell(farewell), [farewell, setFarewell])
  useEffect(() => () => setFarewell(null), [setFarewell])

  const empty = !blocks.length && !outbox && !active && !paused
  const tail = (
    <>
      {outbox ? (
        <div className={blocks.length ? 'mt-8' : ''}>
          <OutboxMessage text={outbox.text} attachments={outbox.attachments} />
        </div>
      ) : null}
      {active ? (
        <div className={blocks.length || outbox ? 'mt-4' : ''}>
          <LiveLine
            sessionId={session.id}
            kind={kind}
            state={state}
            detail={detail}
            since={turnStart}
            step={pendingStep(blocks)}
            modelSince={lastActivity}
            stopping={stopping}
            connected={stream.connected}
            limitReached={Boolean(session.usage?.over_limit)}
            onForceStop={onForceStop}
          />
        </div>
      ) : null}
      {paused ? <PausedCard session={session} detail={detail} /> : null}
      {showFailure ? (
        <div className="mt-4">
          <Notice text={failure} />
        </div>
      ) : null}
      {resumable && !active ? (
        <ResumeLine sessionId={session.id} state={state} />
      ) : stopped && lastBlock?.type !== 'notice' ? (
        <p className="mt-3 text-sm text-faint">Stopped</p>
      ) : null}
      {empty && !resumable ? (
        kind === 'reconstruction' && !harnessId && !running ? (
          <EmptyState
            icon={MessageSquare}
            title="This session did not start"
            className="min-h-60"
            action={
              <Button variant="secondary" onClick={() => useApp.getState().navigate({ name: 'new-reconstruction' })}>
                Start a new reconstruction
              </Button>
            }
          >
            Its agent never started, so there is nothing to resume.
          </EmptyState>
        ) : (
          <EmptyState icon={MessageSquare} title="No messages yet" className="min-h-60">
            {running ? 'Send a message to continue.' : 'Send a message to start the agent.'}
          </EmptyState>
        )
      ) : null}
    </>
  )

  let body
  if (stream.loading) {
    body = (
      <div className="min-h-0 flex-1 overflow-hidden">
        <TranscriptSkeleton />
      </div>
    )
  } else if (stream.error) {
    body = (
      <div className="min-h-0 flex-1">
        <EmptyState
          icon={SearchX}
          title="The transcript could not be loaded"
          action={
            <Button variant="secondary" onClick={stream.reload}>
              Try again
            </Button>
          }
        >
          {stream.error}
        </EmptyState>
      </div>
    )
  } else {
    body = <Transcript ref={transcriptRef} blocks={blocks} session={session} active={active} tail={tail} />
  }

  return (
    <ChatContext.Provider value={chat}>
      <MarkdownLinkContext.Provider value={links}>
      <CallsContext.Provider value={stream.recursiveCalls}>
        <div className="flex h-full flex-col">
          {body}
          {!stream.connected && !stream.error && !active && (
            <p role="status" className="px-4 py-1 text-center text-xs text-warning">
              {navigator.onLine ? 'Reconnecting…' : 'Offline'} · Session updates are paused
            </p>
          )}
          <div className="shrink-0 pb-4 pt-1">
            <div className={COLUMN}>
              {session.view_only ? (
                <SetupNotice tone="neutral">{VIEW_ONLY_TEXT}</SetupNotice>
              ) : (
                <ChatComposer
                  ref={composerRef}
                  session={session}
                  active={active}
                  paused={paused}
                  alive={running}
                  resumable={resumable && !active}
                  stopping={stopping}
                  userCount={built.userCount}
                  inbox={inbox}
                  onInboxChange={refreshInbox}
                  sideChatsVersion={stream.sideChatsVersion}
                  onSent={onSent}
                  onStop={onStop}
                />
              )}
            </div>
          </div>
        </div>
      </CallsContext.Provider>
      </MarkdownLinkContext.Provider>
    </ChatContext.Provider>
  )
}
