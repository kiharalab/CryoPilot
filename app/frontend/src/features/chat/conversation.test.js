// Run with `npm test`: retries keep their client id, question fences read as text,
// and the queue and side-chat helpers.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { chatTitle, clientIdFor, draftKey, messageIdentity, isAmbiguousFailure, isWaiting, newClientId, normalizeInbox, queueStateLabel, readableAnswer, splitQuestion, upsertChat } from './conversation.js'

const fence = (body) => '```cryopilot-question\n' + body + '\n```'

test('client ids are unique and survive only an ambiguous retry of the same message', () => {
  const first = newClientId()
  assert.match(first, /^[0-9a-f-]{32,36}$/)
  assert.notEqual(first, newClientId())

  // An unclear failure keeps the id for the same text, even when the retry goes out as a
  // queued message because the first try did start a turn.
  const last = { clientId: 'abc', content: 'Go on' }
  assert.equal(clientIdFor(last, 'Go on'), 'abc')
  assert.notEqual(clientIdFor(last, 'Go on!'), 'abc')
  assert.notEqual(clientIdFor(null, 'Go on'), 'abc')

  assert.equal(isAmbiguousFailure({ status: 0 }), true)
  assert.equal(isAmbiguousFailure({ status: 502 }), true)
  assert.equal(isAmbiguousFailure({ status: 409 }), false)
  assert.equal(isAmbiguousFailure({ status: 400 }), false)
})

test('a trailing question fence is parsed and shown as text', () => {
  const text = 'I found two layouts.\n\n' + fence('{"prompt": "Which format?", "options": ["Table", "List"]}')
  assert.deepEqual(splitQuestion(text), { text: 'I found two layouts.', question: { prompt: 'Which format?', options: ['Table', 'List'] } })
  assert.equal(readableAnswer(text), 'I found two layouts.\n\n**Which format?**\n\n- Table\n- List')
  // A question with nothing before it, and one without options.
  assert.equal(readableAnswer(fence('{"prompt": "Continue?"}') + '\n'), '**Continue?**')
})

test('anything else keeps the text as written', () => {
  const notLast = fence('{"prompt": "Which?"}') + '\n\nMore text after it.'
  assert.equal(readableAnswer(notLast), notLast)
  // Still streaming, or the model wrote broken JSON.
  const partial = 'Text\n```cryopilot-question\n{"prompt": "Wh'
  assert.equal(readableAnswer(partial), partial)
  const broken = 'Text\n' + fence('{prompt: Which}')
  assert.equal(readableAnswer(broken), broken)
  const noPrompt = 'Text\n' + fence('{"options": ["a"]}')
  assert.equal(readableAnswer(noPrompt), noPrompt)
  const other = 'Text\n```json\n{"prompt": "x"}\n```'
  assert.equal(readableAnswer(other), other)
  assert.equal(readableAnswer(undefined), '')
})

test('queue items and the inbox', () => {
  assert.equal(isWaiting({ state: 'pending' }), true)
  assert.equal(isWaiting({ state: 'something-new' }), true)
  assert.equal(isWaiting({ state: 'dispatched' }), false)
  assert.equal(isWaiting({ state: 'cancelled' }), false)
  assert.equal(queueStateLabel({ state: 'pending', mode: 'queue' }), 'Queued')
  assert.equal(queueStateLabel({ state: 'pending', mode: 'steer' }), 'Next step')
  assert.equal(queueStateLabel({ state: 'dispatched', mode: 'steer' }), 'Sending')
  assert.equal(queueStateLabel({ state: 'retrying' }), 'Retrying')

  assert.deepEqual(normalizeInbox(null), { queue: [], held: false, question: null })
  assert.deepEqual(normalizeInbox({ queue: [{ id: 1 }], held: 1, question: { id: 'q', prompt: 'Why?' } }), {
    queue: [{ id: 1 }],
    held: true,
    question: { id: 'q', prompt: 'Why?', options: [] },
  })
})

test('side chats merge by id and get a title', () => {
  const a = { id: 'a', title: 'A', messages: [] }
  const b = { id: 'b', title: '', messages: [{ role: 'user', content: 'What is the current resolution?\nThanks' }] }
  assert.deepEqual(upsertChat([a], b), [b, a])
  const a2 = { ...a, title: 'A2' }
  assert.deepEqual(upsertChat([b, a], a2), [a2, b])
  assert.equal(chatTitle(b), 'What is the current resolution?')
  assert.equal(chatTitle({ messages: [] }), 'New chat')
})


test('the draft and retry id follow the question and attachments', () => {
  assert.equal(draftKey('s'), 'cryopilot-draft:s')
  assert.notEqual(draftKey('s', 'q1'), draftKey('s', 'q2'))
  const last = { clientId: 'same', content: messageIdentity('yes', [{ path: 'a' }], 'q1') }
  assert.equal(clientIdFor(last, messageIdentity('yes', [{ path: 'a' }], 'q1')), 'same')
  assert.notEqual(clientIdFor(last, messageIdentity('yes', [{ path: 'b' }], 'q1')), 'same')
  assert.notEqual(clientIdFor(last, messageIdentity('yes', [{ path: 'a' }], 'q2')), 'same')
})

test('invalid choices stay visible as ordinary text and only the final fence is parsed', () => {
  for (const options of [null, 1, [''], ['abc', ' abc'], ['x'.repeat(201)], Array.from('1234567')]) {
    const text = fence(JSON.stringify({ prompt: 'Which?', options }))
    assert.equal(readableAnswer(text), text)
  }
  const first = fence('{"prompt":"An example?"}')
  const second = fence('{"prompt":"Continue?"}')
  assert.equal(readableAnswer(first + '\n' + second), first + '\n\n**Continue?**')
})
