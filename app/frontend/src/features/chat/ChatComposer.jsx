// The message box under a conversation. Sends follow-up messages (with
// attachments for the modeling agent), queues them or steers the running turn
// while the agent works, answers the agent's questions, stops a running turn,
// and explains what is missing when the server refuses a message.
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { CircleAlert, CornerDownRight, ListPlus, X } from 'lucide-react'
import { api } from '../../lib/api'
import { read, readJSON, write, writeJSON } from '../../lib/storage'
import { cx } from '../../lib/cx'
import { useApp } from '../../store/app'
import { Composer } from '../../components/Composer'
import { Button, IconButton, Segmented, Tip } from '../../components/ui'
import { AttachMenu, attachmentChip } from '../attachments/AttachMenu'
import { effortLabel } from '../new/AgentChips'
import { SpendingControl } from './SpendingControl'
import { LocalModelStats } from './LocalModelStats'
import { QuestionCard, QueueList } from './Inbox'
import { SideChats } from './SideChats'
import { clientIdFor, draftKey, EMPTY_INBOX, isAmbiguousFailure, messageIdentity } from './conversation'

/** How a message reaches a working agent: after its turn, or at its next step. */
const RUNNING_MODES = [
  { value: 'queue', label: 'Queue', icon: ListPlus },
  { value: 'steer', label: 'Steer', icon: CornerDownRight },
]

/** The button that fixes a missing credential, by the service the server names in `err.setup`. */
export const SETUP_ACTIONS = {
  openai: 'Add OpenAI key',
  anthropic: 'Add Anthropic key',
  gemini: 'Add Gemini key',
  cryosparc: 'Sign in to CryoSPARC',
  cryozeta: 'Sign in to CryoZeta',
}

function placeholderFor(kind, { active, paused, alive, resumable, reconstructionSupported, mode, question }) {
  if (paused) return 'Paused at the spending limit. Queue a message for when it continues.'
  if (active) return mode === 'steer' ? 'Steer the agent: it reads this at its next step' : 'Queue a message for after this turn'
  if (question) return 'Type your answer'
  if (!alive) {
    if (kind === 'reconstruction' && reconstructionSupported === false) {
      return 'The reconstruction agent resumes only on the Linux computer where CryoSPARC runs'
    }
    // Starting the agent first finishes the interrupted turn; a message waits for it.
    if (resumable) return 'Resume the unfinished turn, or send a message to run after it'
    return 'The agent is stopped. Send a message to start it again.'
  }
  return kind === 'reconstruction'
    ? 'Ask about a job, change the strategy, or tell the agent to continue'
    : 'Ask the modeling agent to build, fit, validate, or refine'
}

/** The attachment as api.js documents it; the label is only for chips. */
function attachmentPayload(attachment) {
  if (attachment.type === 'cryosparc_map') {
    const { type, session_id: sessionId, job_uid: jobUid, name } = attachment
    return { type, session_id: sessionId, job_uid: jobUid, name }
  }
  if (attachment.type === 'file') return { type: attachment.type, root: attachment.root, path: attachment.path }
  return attachment
}

/** {model, effort} the session runs with; either may be empty. */
function modelChoice(session) {
  const config = session.config || {}
  if (session.kind === 'modeling') return { model: config.model, effort: config.reasoning_effort }
  return {
    model: session.harness?.model || config.agent?.model,
    effort: session.harness?.reasoning?.effort || config.agent?.reasoning_effort,
  }
}

/**
 * session, active (a turn is running), paused (a turn is held at the spending limit), alive (the agent process is up),
 * resumable (a stopped reconstruction can finish its interrupted turn),
 * userCount (user messages in the transcript so far), onStop(), and
 * onSent({text, attachments, baseline}) after the server accepted a message;
 * baseline is userCount from before sending, since the transcript may record
 * the message before the request returns.
 * inbox ({queue, held, question}, see useInbox), onInboxChange() after a queue action or send,
 * sideChatsVersion (see useSessionStream).
 * While a turn runs (or is paused) messages are queued or steer it instead of starting a turn,
 * so onSent is not called for them: the queue list shows them until the agent takes them.
 * Ref: {focus(), restore(text), append(text)}: restore puts back a message that did not reach
 * the agent, unless the user has started typing a new one; append adds text to the draft.
 */
export const ChatComposer = forwardRef(function ChatComposer(
  {
    session,
    active,
    paused = false,
    alive,
    resumable = false,
    stopping,
    userCount = 0,
    inbox = EMPTY_INBOX,
    onInboxChange,
    sideChatsVersion = 0,
    onSent,
    onStop,
  },
  ref,
) {
  const patchSession = useApp((state) => state.patchSession)
  const openSettings = useApp((state) => state.openSettings)
  const reconstructionSupported = useApp((state) => state.setup?.platform?.reconstruction_supported)
  // A new question on another device must never inherit the previous answer
  // or an unrelated draft. Keep the main draft available after answering.
  const question = inbox.question
  const key = draftKey(session.id, question?.id)
  const retryKey = key + ':retry'
  const filesKey = key + ':files'
  const [draft, setDraft] = useState(() => read(key, ''))
  const [attachments, setAttachments] = useState(() => readJSON(filesKey, []))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [spendingOpen, setSpendingOpen] = useState(false)
  // While the agent works: 'queue' or 'steer'. Steering needs a turn that is running, not paused.
  const [runningMode, setRunningMode] = useState('queue')
  const composerRef = useRef(null)
  // An in-flight send can finish while this session is closed and reopened.
  // Clear only the submitted copy, never an edit made since the send.
  const [draftOwner, setDraftOwner] = useState(key)
  if (draftOwner !== key) {
    setDraftOwner(key)
    setDraft(read(key, ''))
    setAttachments(readJSON(filesKey, []))
    setError(null)
  }
  useEffect(() => {
    const clearSent = ({ detail }) => {
      if (detail.key !== key) return
      setDraft((current) => current === detail.draft ? '' : current)
      setAttachments((current) => current.filter((file) => !detail.files.includes(attachmentChip(file).key)))
    }
    window.addEventListener('cryopilot:sent', clearSent)
    return () => window.removeEventListener('cryopilot:sent', clearSent)
  }, [key])
  const modeling = session.kind === 'modeling'
  const working = active || paused
  const mode = !working ? 'send' : active && runningMode === 'steer' ? 'steer' : 'queue'

  // Persist edits, not renders. A second window can be editing this session
  // while the first one finishes sending.
  const edit = (value) => {
    write(key, value || null)
    setDraft(value)
  }
  const attach = (files) => {
    writeJSON(filesKey, files.length ? files : null)
    setAttachments(files)
  }
  // Adds text (an answer from a side chat) after what is already typed.
  const appendDraft = (text) => {
    edit(draft.trim() ? `${draft.trimEnd()}\n\n${text}` : text)
    composerRef.current?.focus()
  }
  useImperativeHandle(ref, () => ({
    focus: () => composerRef.current?.focus(),
    restore: (text) => { if (!draft.trim()) edit(text) },
    append: appendDraft,
  }))

  const chips = attachments.map(attachmentChip)
  const addAttachment = (attachment) => {
    const id = attachmentChip(attachment).key
    if (!chips.some((chip) => chip.key === id)) attach([...attachments, attachment])
  }
  const removeAttachment = (id) => attach(attachments.filter((file) => attachmentChip(file).key !== id))

  /**
   * Sends `text` with the current attachments. `answer` sends an option picked
   * for the agent's question, without attachments and leaving the draft alone;
   * otherwise the draft is sent (or queued, or steers).
   */
  const deliver = async (text, { answer = false } = {}) => {
    const files = answer || !modeling ? [] : attachments
    if ((!text && !files.length) || busy) return
    const baseline = userCount
    const sessionId = session.id
    const sendMode = answer ? 'send' : mode
    // A message sent while no turn runs answers the open question.
    const questionId = sendMode === 'send' && question ? question.id : null
    const payload = files.map(attachmentPayload)
    const content = messageIdentity(text, payload, questionId)
    const clientId = clientIdFor(readJSON(retryKey), content)
    writeJSON(retryKey, { content, clientId })
    const forget = () => {
      if (readJSON(retryKey)?.clientId === clientId) write(retryKey, null)
    }
    const sentDraft = answer ? null : draft
    setBusy(true)
    setError(null)
    try {
      const updated = await api.sendMessage(sessionId, text, payload, {
        mode: sendMode,
        clientId,
        questionId,
      })
      forget()
      if (updated?.id) patchSession(updated)
      if (sendMode === 'send') onSent?.({ text, attachments: files, baseline })
      onInboxChange?.()
      if (sentDraft !== null) {
        if (read(key) === sentDraft) write(key, null)
        if (read(filesKey) === JSON.stringify(files)) write(filesKey, null)
        const detail = { key, draft: sentDraft, files: files.map((file) => attachmentChip(file).key) }
        window.dispatchEvent(new CustomEvent('cryopilot:sent', { detail }))
      }
    } catch (err) {
      if (!isAmbiguousFailure(err)) forget()
      setError({ message: err.message, setup: err.setup, spendingLimit: Boolean(err.data?.spending_limit) })
      onInboxChange?.()
    } finally {
      setBusy(false)
    }
  }

  const submit = () => deliver(draft.trim())

  const { model, effort } = modelChoice(session)
  const local = session.usage?.local || model?.startsWith('ollama/')

  return (
    <div className="@container w-full">
      {question && !working ? <QuestionCard question={question} disabled={busy} onAnswer={(option) => deliver(option, { answer: true })} /> : null}
      <QueueList sessionId={session.id} inbox={inbox} active={active} onChange={onInboxChange} />
      {error ? (
        <div className="mb-2 flex items-start gap-2.5 rounded-xl border border-line bg-elevated px-3.5 py-2.5 shadow-popover">
          <CircleAlert size={15} strokeWidth={1.75} className="mt-0.5 shrink-0 text-danger" />
          <p className="min-w-0 flex-1 text-sm text-fg">{error.message}</p>
          {error.setup ? (
            <Button size="sm" variant="secondary" onClick={() => openSettings('accounts')} className="-my-0.5">
              {SETUP_ACTIONS[error.setup] || 'Open settings'}
            </Button>
          ) : null}
          {error.spendingLimit ? (
            <Button size="sm" variant="secondary" onClick={() => setSpendingOpen(true)} className="-my-0.5">
              Change the limit
            </Button>
          ) : null}
          <IconButton icon={X} label="Dismiss" size="xs" onClick={() => setError(null)} className="-mr-1" />
        </div>
      ) : null}
      <Composer
        ref={composerRef}
        value={draft}
        onChange={edit}
        onSubmit={submit}
        canSubmit={Boolean(draft.trim()) || (modeling && attachments.length > 0)}
        running={working}
        sendWhileRunning
        sendLabel={mode === 'steer' ? 'Steer the agent' : mode === 'queue' ? 'Queue the message' : question ? 'Answer' : 'Send'}
        onStop={stopping ? undefined : onStop}
        busy={busy}
        autoFocus
        attachments={chips}
        onRemoveAttachment={modeling ? removeAttachment : undefined}
        placeholder={placeholderFor(session.kind, { active, paused, alive, resumable, reconstructionSupported, mode, question })}
        toolbarLeft={
          <>
            {modeling ? <AttachMenu projectId={session.project_id} onAttach={addAttachment} disabled={busy} /> : null}
            <SideChats sessionId={session.id} version={sideChatsVersion} onUseAnswer={appendDraft} />
            {working ? (
              <Segmented
                size="sm"
                ariaLabel="How the message reaches the agent"
                value={mode}
                onChange={setRunningMode}
                options={RUNNING_MODES.map((option) => ({ ...option, disabled: option.value === 'steer' && !active }))}
              />
            ) : null}
          </>
        }
        toolbarRight={local ? (
          <LocalModelStats key={session.id} session={session} model={model} active={active} />
        ) : (
          <>
            <SpendingControl session={session} open={spendingOpen} onOpenChange={setSpendingOpen} />
            {model || effort ? (
              <Tip label={effort ? 'Model and reasoning effort for this session' : 'Model for this session'}>
                <span className={cx('mr-1 inline-flex min-w-0 select-none items-center gap-1.5 text-xs text-faint', !modeling && 'pl-2')}>
                  {model ? <span className="truncate">{model}</span> : null}
                  {effort ? <span className="shrink-0">{effortLabel(effort)}</span> : null}
                </span>
              </Tip>
            ) : null}
          </>
        )}
      />
    </div>
  )
})
