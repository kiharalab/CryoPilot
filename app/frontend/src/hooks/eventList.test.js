// Run with `npm test`: the event list a session view keeps, with records the server took back.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mergeById, removeById } from './eventList.js'

const rec = (id, kind = 'tool_call') => ({ id, kind, payload: {} })

test('records merge in id order without repeats', () => {
  const list = mergeById([rec(1), rec(3)], [rec(3), rec(2), rec(4)])
  assert.deepEqual(list.map((entry) => entry.id), [1, 2, 3, 4])
  const same = [rec(1)]
  assert.equal(mergeById(same, [rec(1)]), same)
})

test('a removed record leaves the list, and an unknown id changes nothing', () => {
  const list = [rec(1), rec(2, 'user'), rec(3)]
  const { list: next, removed } = removeById(list, 2)
  assert.deepEqual(next.map((entry) => entry.id), [1, 3])
  assert.equal(removed.kind, 'user')
  const unknown = removeById(list, 9)
  assert.equal(unknown.list, list)
  assert.equal(unknown.removed, null)
})

test('a removed record does not come back from a catch-up answered before the removal', () => {
  const removedIds = new Set()
  let list = mergeById([], [rec(1), rec(2, 'user')], removedIds)
  removedIds.add(2)
  list = removeById(list, 2).list
  // The stale catch-up still holds record 2.
  list = mergeById(list, [rec(1), rec(2, 'user'), rec(3)], removedIds)
  assert.deepEqual(list.map((entry) => entry.id), [1, 3])
  // A removal that came first keeps the record out when it arrives later.
  removedIds.add(5)
  list = mergeById(list, [rec(5, 'user')], removedIds)
  assert.deepEqual(list.map((entry) => entry.id), [1, 3])
})
