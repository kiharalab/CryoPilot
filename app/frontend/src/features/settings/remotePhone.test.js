import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  accessTokenProblem, connectionLabel, formatCountdown, isCustomRelay, machineIdGroups, pairingImage, pollRemoteStatus, relayHost, relayUrlProblem,
  remainingFraction, secondsLeft,
} from './remotePhone.js'

test('the connection label follows the relay state', () => {
  assert.deepEqual(connectionLabel({ enabled: false, state: 'connected' }), { label: 'Off', dot: null })
  assert.equal(connectionLabel({ enabled: true, state: 'connected', connected_clients: 0 }).label, 'Connected to the relay')
  assert.equal(connectionLabel({ enabled: true, state: 'connected', connected_clients: 2 }).label, 'Connected · 2 iPhones online')
  assert.equal(connectionLabel({ enabled: true, state: 'connecting' }).dot, 'connecting')
  assert.equal(connectionLabel({ enabled: true, state: 'retrying', error: 'Cannot reach the relay.' }).label, 'Not connected: Cannot reach the relay.')
})

test('the pairing countdown uses the time the code arrived, not the server clock', () => {
  assert.equal(secondsLeft(300, 10_000, 10_000), 300)
  assert.equal(secondsLeft(300, 10_000, 70_500), 240)
  assert.equal(secondsLeft(300, 10_000, 400_000), 0)
  assert.equal(secondsLeft(undefined, 10_000, 10_000), 0)
  assert.equal(formatCountdown(300), '5:00')
  assert.equal(formatCountdown(65), '1:05')
  assert.equal(formatCountdown(-3), '0:00')
})

test('the countdown bar is the share of the code lifetime left, clamped to 0..1', () => {
  assert.equal(remainingFraction(300, 300), 1)
  assert.equal(remainingFraction(150, 300), 0.5)
  assert.equal(remainingFraction(0, 300), 0)
  assert.equal(remainingFraction(400, 300), 1)
  assert.equal(remainingFraction(10, 0), 0)
  assert.equal(remainingFraction(10, undefined), 0)
})

test('the machine ID shows its first 16 characters in groups of four', () => {
  assert.equal(machineIdGroups('3c3dc277109134cbdeadbeef'), '3c3d c277 1091 34cb')
  assert.equal(machineIdGroups('abcdef'), 'abcd ef')
  assert.equal(machineIdGroups(''), '')
  assert.equal(machineIdGroups(undefined), '')
})

test('relay addresses must be wss, or ws on this computer', () => {
  assert.equal(relayUrlProblem('wss://relay.cryopilot.org'), '')
  assert.equal(relayUrlProblem('ws://127.0.0.1:9000'), '')
  assert.equal(relayUrlProblem('ws://localhost:9000'), '')
  assert.equal(relayUrlProblem('ws://[::1]:9000'), '')
  assert.equal(relayUrlProblem(''), '')
  assert.notEqual(relayUrlProblem('ws://relay.example.org'), '')
  assert.notEqual(relayUrlProblem('ws://127.0.0.1.evil.com'), '')
  assert.notEqual(relayUrlProblem('https://relay.example.org'), '')
  assert.notEqual(relayUrlProblem('wss://user:pw@relay.example.org'), '')
  assert.notEqual(relayUrlProblem('not a url'), '')
})

test('pairing image has crisp black modules and a four-module white quiet zone', async () => {
  const { src, size } = await pairingImage('cryopilot://pair?v=1&code=example')
  const svg = decodeURIComponent(src.split(',')[1])
  assert.equal(size % Number(svg.match(/viewBox="0 0 (\d+) /)[1]), 0)
  assert.ok(size <= 224)
  assert.match(svg, /shape-rendering="crispEdges"/)
  assert.match(svg, /fill="#ffffff"/i)
  assert.match(svg, /stroke="#000000" d="M4 4.5h7/)
  assert.doesNotMatch(svg, /cryopilot:|example/)
})

test('status polling aborts in-flight work and ignores a late response', async () => {
  let complete
  let signal
  const results = []
  const stop = pollRemoteStatus((pending) => {
    signal = pending
    return new Promise((resolve) => { complete = resolve })
  }, (value) => results.push(value), assert.fail, 1)
  assert.equal(signal.aborted, false)
  stop()
  assert.equal(signal.aborted, true)
  complete('stale')
  await Promise.resolve()
  assert.deepEqual(results, [])
})

test('status polling does not overlap and stops after an error', async () => {
  let calls = 0
  let release
  const errors = []
  const stop = pollRemoteStatus(async () => {
    calls++
    await new Promise((resolve) => { release = resolve })
    throw new Error('offline')
  }, assert.fail, (error) => errors.push(error.message), 1)
  await new Promise((resolve) => setTimeout(resolve, 10))
  assert.equal(calls, 1)
  release()
  await new Promise((resolve) => setImmediate(resolve))
  stop()
  await new Promise((resolve) => setTimeout(resolve, 10))
  assert.equal(calls, 1)
  assert.deepEqual(errors, ['offline'])
})

test('URL normalization cannot turn an ambiguous address into accepted loopback', () => {
  for (const address of [
    'ws://127.1', 'ws://2130706433', 'ws://localhost:0', 'ws://localhost:', 'wss://relay.example/#',
    'ws://localhost\\example', 'ws://localhost?', 'wss:///relay.example', 'wss://@relay.example', 'wss://%72elay.example',
  ]) {
    assert.notEqual(relayUrlProblem(address), '', address)
  }
})

test('only a relay other than the CryoPilot relay counts as custom', () => {
  assert.equal(isCustomRelay('wss://relay.cryopilot.org'), false)
  assert.equal(isCustomRelay(' WSS://relay.cryopilot.org/ '), false)
  assert.equal(isCustomRelay(''), false)
  assert.equal(isCustomRelay(undefined), false)
  assert.equal(isCustomRelay('wss://relay.lab.example'), true)
  assert.equal(isCustomRelay('ws://127.0.0.1:9000'), true)
})

test('the custom relay note shows just the host and port', () => {
  assert.equal(relayHost('wss://relay.lab.example:8443/relay'), 'relay.lab.example:8443')
  assert.equal(relayHost('ws://127.0.0.1:9000'), '127.0.0.1:9000')
  assert.equal(relayHost('odd'), 'odd')
})

test('relay access tokens must be printable ASCII, like the server requires', () => {
  assert.equal(accessTokenProblem('s3cret-Token_1.~'), '')
  assert.equal(accessTokenProblem('  padded  '), '')
  assert.equal(accessTokenProblem(''), '')
  assert.notEqual(accessTokenProblem('caf\u00e9'), '')
  assert.notEqual(accessTokenProblem('tab\tinside'), '')
})
