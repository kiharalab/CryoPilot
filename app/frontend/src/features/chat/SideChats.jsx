// Side chats: questions about a session that the model answers from its context
// without reaching the agent, so they are safe while a turn runs. They cannot
// change anything; an answer worth acting on can be added to the main message.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowUp, CornerDownLeft, MessagesSquare, Plus, Trash2 } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { useApp } from '../../store/app'
import { Markdown } from '../../components/Markdown'
import { Button, IconButton, InlineError, Popover, PopoverContent, PopoverTrigger, Spinner, Tip } from '../../components/ui'
import { chatTitle, clientIdFor, isAmbiguousFailure, upsertChat } from './conversation'

/**
 * The toolbar button and its panel. `version` changes when the server says the
 * chats changed; onUseAnswer(text) adds an answer to the main message box.
 */
export function SideChats({ sessionId, version, onUseAnswer }) {
  const toast = useApp((state) => state.toast)
  const [open, setOpen] = useState(false)
  const [chats, setChats] = useState([])
  const [loaded, setLoaded] = useState(false)
  // The chat on screen; null shows the list (and starts a new chat on send).
  const [chatId, setChatId] = useState(null)
  const [drafts, setDrafts] = useState({})
  const draft = drafts[chatId] || ''
  const setDraft = (text) => setDrafts((current) => ({ ...current, [chatId]: text }))
  // The question waiting for its answer: {chatId, content}. Kept apart from `chats`,
  // so a refetch while the model writes does not drop it from the screen.
  const [pending, setPending] = useState(null)
  const [error, setError] = useState('')
  // The last send that may have reached the server; resending it keeps its client id.
  const failedRef = useRef(null)
  const inputRef = useRef(null)
  // Each list request and each applied answer takes a number; a list that comes back
  // after a newer answer was applied is dropped, so it cannot hide that answer.
  const sequenceRef = useRef(0)

  const load = useCallback(async () => {
    const sequence = ++sequenceRef.current
    try {
      const data = await api.sideChats(sessionId)
      if (sequence !== sequenceRef.current) return
      setChats(Array.isArray(data?.chats) ? data.chats : [])
      setLoaded(true)
    } catch (err) {
      if (sequence === sequenceRef.current) setError(err.message)
    }
  }, [sessionId])

  useEffect(() => {
    if (open) load()
  }, [open, version, load])

  const chat = chatId ? chats.find((item) => item.id === chatId) : null
  // A chat deleted elsewhere goes back to the list.
  useEffect(() => {
    if (loaded && chatId && !chat && pending?.chatId !== chatId) setChatId(null)
  }, [loaded, chatId, chat, pending])

  const send = async () => {
    const content = draft.trim()
    if (!content || pending) return
    const target = chatId
    const identity = JSON.stringify([target, content])
    const clientId = clientIdFor(failedRef.current, identity)
    setPending({ chatId: target, content })
    setDraft('')
    setError('')
    try {
      const result = await api.askSideChat(sessionId, { content, client_id: clientId, ...(target ? { chat_id: target } : {}) })
      failedRef.current = null
      sequenceRef.current += 1
      setChats((current) => upsertChat(current, result))
      // Still looking at the chat that was asked (or at the list for a new one): show the answer.
      setChatId((current) => (current === target && result?.id ? result.id : current))
    } catch (err) {
      failedRef.current = isAmbiguousFailure(err) ? { content: identity, clientId } : null
      setError(err.message)
      setDrafts((current) => ({ ...current, [target]: current[target] || content }))
    } finally {
      setPending(null)
    }
  }

  const remove = async (id) => {
    try {
      await api.deleteSideChat(sessionId, id)
      sequenceRef.current += 1
      setChats((current) => current.filter((item) => item.id !== id))
      if (chatId === id) setChatId(null)
    } catch (err) {
      toast({ title: 'Could not delete the side chat', description: err.message, tone: 'error' })
    }
  }

  const addAnswer = (text) => {
    onUseAnswer(text)
    setOpen(false)
  }

  const messages = chat?.messages || []
  const showPending = pending && pending.chatId === chatId
  // The server may already list the question while the answer is written.
  const last = messages[messages.length - 1]
  const pendingShown = showPending && last?.role === 'user' && last.content === pending.content

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <Tip label="Side chat: ask about this session without interrupting the agent">
        <PopoverTrigger asChild>
          <button
            type="button"
            aria-label="Side chats"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2 text-xs font-medium text-muted transition-colors hover:bg-hover hover:text-fg data-[state=open]:bg-hover data-[state=open]:text-fg"
          >
            <MessagesSquare size={15} strokeWidth={1.75} />
            <span className="hidden @md:inline">Side chat</span>
            {pending ? <Spinner size={12} /> : null}
          </button>
        </PopoverTrigger>
      </Tip>
      <PopoverContent
        side="top"
        align="start"
        className="flex max-h-[min(70vh,640px)] w-[min(440px,calc(100vw-32px))] flex-col"
        onOpenAutoFocus={(event) => {
          event.preventDefault()
          inputRef.current?.focus()
        }}
        // Closing after "Add to message" leaves focus in the main message box, not on this button.
        onCloseAutoFocus={(event) => event.preventDefault()}
      >
        <div className="flex items-center gap-1.5 border-b border-line px-2 py-1.5">
          {chatId ? <IconButton icon={ArrowLeft} label="All side chats" size="sm" disabled={Boolean(pending)} onClick={() => setChatId(null)} /> : null}
          <p className={cx('min-w-0 flex-1 truncate text-sm font-medium text-fg', !chatId && 'pl-1.5')}>{chat ? chatTitle(chat) : 'Side chats'}</p>
          {chatId ? (
            <>
              <IconButton icon={Plus} label="New side chat" size="sm" disabled={Boolean(pending)} onClick={() => setChatId(null)} />
              <IconButton icon={Trash2} label="Delete this side chat" size="sm" disabled={Boolean(pending)} onClick={() => remove(chatId)} />
            </>
          ) : null}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2.5">
          {chatId ? (
            <div className="flex flex-col gap-3">
              {messages.map((message, index) =>
                message.role === 'user' ? (
                  <div key={index} className="ml-auto max-w-[85%] whitespace-pre-wrap break-words rounded-xl bg-subtle px-3 py-2 text-sm text-fg">
                    {message.content}
                  </div>
                ) : (
                  <div key={index} className="group/answer">
                    <Markdown size="sm">{message.content}</Markdown>
                    <Button size="xs" variant="ghost" icon={CornerDownLeft} className="-ml-2 mt-0.5" onClick={() => addAnswer(message.content)}>
                      Add to message
                    </Button>
                  </div>
                ),
              )}
              {showPending ? <PendingQuestion text={pendingShown ? null : pending.content} /> : null}
            </div>
          ) : (
            <ChatList chats={chats} loaded={loaded} pending={pending} onOpen={setChatId} onDelete={remove} />
          )}
        </div>

        <div className="border-t border-line p-2">
          {error ? <InlineError className="mb-1.5 px-1">{error}</InlineError> : null}
          <div className="flex items-end gap-1.5 rounded-xl border border-line bg-canvas px-2.5 py-1.5 focus-within:border-line-strong">
            <textarea
              ref={inputRef}
              value={draft}
              rows={1}
              placeholder={chatId ? 'Ask a follow-up' : 'Ask about this session'}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  send()
                }
              }}
              className="max-h-32 min-h-[22px] flex-1 resize-none bg-transparent py-0.5 text-sm leading-[22px] text-fg placeholder:text-faint focus:outline-none"
            />
            <button
              type="button"
              aria-label="Ask"
              onClick={send}
              disabled={!draft.trim() || Boolean(pending)}
              className={cx(
                'flex h-7 w-7 shrink-0 items-center justify-center rounded-full transition-colors',
                draft.trim() && !pending ? 'bg-brand text-brand-fg hover:bg-brand-hover' : 'bg-subtle text-faint',
              )}
            >
              <ArrowUp size={14} strokeWidth={2.25} />
            </button>
          </div>
          <p className="mt-1.5 px-1 text-xs text-faint">Answers come from the session so far. Side chats have no tools and count toward session usage.</p>
        </div>
      </PopoverContent>
    </Popover>
  )
}

/** The question just asked (unless the chat lists it already) and a spinner for its answer. */
function PendingQuestion({ text }) {
  return (
    <>
      {text ? <div className="ml-auto max-w-[85%] whitespace-pre-wrap break-words rounded-xl bg-subtle px-3 py-2 text-sm text-fg opacity-70">{text}</div> : null}
      <p className="flex items-center gap-2 text-sm text-muted">
        <Spinner size={13} /> Thinking…
      </p>
    </>
  )
}

function ChatList({ chats, loaded, pending, onOpen, onDelete }) {
  if (pending && !pending.chatId) return <PendingQuestion text={pending.content} />
  if (!loaded) {
    return (
      <p className="flex items-center gap-2 py-2 text-sm text-muted">
        <Spinner size={13} /> Loading side chats…
      </p>
    )
  }
  if (!chats.length) {
    return <p className="py-2 text-sm text-muted">Ask a question about this session, its jobs, or its files. The agent keeps working.</p>
  }
  return (
    <ul className="-mx-1.5 flex flex-col">
      {chats.map((chat) => (
        <li key={chat.id} className="group/chat flex items-center rounded-lg hover:bg-hover">
          <button type="button" onClick={() => onOpen(chat.id)} className="min-w-0 flex-1 truncate px-2 py-1.5 text-left text-sm text-fg">
            {chatTitle(chat)}
          </button>
          {pending?.chatId === chat.id ? <Spinner size={12} className="mr-2" /> : null}
          <IconButton
            icon={Trash2}
            label="Delete this side chat"
            size="xs"
            className="mr-1 opacity-0 group-hover/chat:opacity-100 focus-visible:opacity-100"
            onClick={() => onDelete(chat.id)}
          />
        </li>
      ))}
    </ul>
  )
}
