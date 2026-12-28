// Plain helpers for talking to a running agent: message ids for safe retries,
// the agent's structured questions, the message queue, and side chats.
// No React here, so `npm test` can cover them (conversation.test.js).

// --------------------------------------------------------------- client ids
/**
 * A random id for one message. crypto.randomUUID only exists in secure contexts,
 * and CryoPilot is often opened over plain HTTP on a lab network.
 */
export function newClientId() {
  const cryptoApi = globalThis.crypto
  if (cryptoApi?.randomUUID) {
    try {
      return cryptoApi.randomUUID()
    } catch {
      // not a secure context
    }
  }
  const bytes = new Uint8Array(16)
  if (cryptoApi?.getRandomValues) cryptoApi.getRandomValues(bytes)
  else for (let index = 0; index < bytes.length; index += 1) bytes[index] = Math.floor(Math.random() * 256)
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
}

/**
 * True when a failed request may still have reached the server: no answer at all,
 * or a server error. Retrying it must reuse the same client id so it is not recorded twice.
 */
export function isAmbiguousFailure(err) {
  const status = err?.status
  return status === 0 || status === undefined || status >= 500
}

// Scope answers by question so a second device can't turn a half-written
// answer into a response to a different question.
export function draftKey(sessionId, questionId) {
  return `cryopilot-draft:${sessionId}` + (questionId ? ':answer:' + questionId : '')
}

// The mode can change after a lost response (e.g. send to queue).
// A change to the actual request, including its files, needs a fresh id.
export function messageIdentity(text, attachments, questionId) {
  return JSON.stringify([text, attachments, questionId])
}

export function clientIdFor(last, content) {
  return last && last.content === content ? last.clientId : newClientId()
}

// ---------------------------------------------------------------- questions
// An agent asks a structured question by ending its answer with
//   ```cryopilot-question
//   {"prompt": "Which format?", "options": ["Table", "List"]}
//   ```
// Only a fence at the very end counts, and only when its JSON parses.
const QUESTION_FENCE = /(?:^|\n)[ \t]*```cryopilot-question[ \t]*\n((?:(?![ \t]*```).*\n)*?)[ \t]*```[ \t]*\s*$/

/** {text (the answer without the fence), question: {prompt, options} or null}. */
export function splitQuestion(text) {
  const source = String(text ?? '')
  const match = QUESTION_FENCE.exec(source)
  if (!match) return { text: source, question: null }
  let parsed
  try {
    parsed = JSON.parse(match[1])
  } catch {
    return { text: source, question: null }
  }
  const prompt = typeof parsed?.prompt === 'string' ? parsed.prompt.trim() : ''
  // Match agent_question.py. Invalid fences stay visible as ordinary text.
  const raw = parsed?.options === undefined ? [] : parsed.options
  if (!prompt || [...prompt].length > 2000 || !Array.isArray(raw) || raw.length > 6) {
    return { text: source, question: null }
  }
  const options = raw.map((option) => typeof option === 'string' ? option.trim() : '')
  if (options.some((option) => !option || [...option].length > 200) || new Set(options).size !== options.length) {
    return { text: source, question: null }
  }
  return { text: source.slice(0, match.index).trimEnd(), question: { prompt, options } }
}

/** An answer as the transcript shows it: a trailing question fence becomes readable text. */
export function readableAnswer(text) {
  const { text: body, question } = splitQuestion(text)
  if (!question) return body
  const lines = [`**${question.prompt}**`]
  if (question.options.length) lines.push('', ...question.options.map((option) => `- ${option}`))
  return body ? `${body}\n\n${lines.join('\n')}` : lines.join('\n')
}

// -------------------------------------------------------------------- queue
// Server states (app/server/store.py): pending (queued), dispatched (handed to the
// agent, not yet taken up), delivered, cancelled. Any other state counts as waiting,
// so a state added later still offers cancel rather than hiding it.
const TAKEN_STATES = new Set(['dispatched', 'delivered', 'cancelled'])

export const QUEUE_STATE_LABELS = {
  pending: 'Queued',
  dispatched: 'Sending',
  delivered: 'Sent',
  cancelled: 'Cancelled',
}

/** The message can still be cancelled (and, if queued for later, sent to the running turn). */
export function isWaiting(item) {
  return !TAKEN_STATES.has(item?.state)
}

export function queueStateLabel(item) {
  const state = item?.state || 'pending'
  if (item?.mode === 'steer' && isWaiting(item)) return 'Next step'
  return QUEUE_STATE_LABELS[state] || state.charAt(0).toUpperCase() + state.slice(1)
}

export const EMPTY_INBOX = Object.freeze({ queue: [], held: false, question: null })

/** The inbox as the server sent it, with missing fields filled in. */
export function normalizeInbox(data) {
  const question = data?.question && data.question.id ? data.question : null
  return {
    queue: Array.isArray(data?.queue) ? data.queue : [],
    held: Boolean(data?.held),
    question: question ? { id: question.id, prompt: String(question.prompt || ''), options: Array.isArray(question.options) ? question.options : [] } : null,
  }
}

// --------------------------------------------------------------- side chats
/** Match the server's most-recently-updated order after a follow-up. */
export function upsertChat(chats, chat) {
  if (!chat?.id) return chats
  return [chat, ...chats.filter((existing) => existing.id !== chat.id)]
}

/** A title for a chat the server has not named: its first question, shortened. */
export function chatTitle(chat) {
  if (chat?.title) return chat.title
  const first = chat?.messages?.find((message) => message.role === 'user')?.content || ''
  const line = first.trim().split('\n')[0]
  return line.length > 60 ? `${line.slice(0, 57)}…` : line || 'New chat'
}
