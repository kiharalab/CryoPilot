// Helpers for Settings > iPhone: the connection label, the pairing countdown,
// and the custom relay checks. Kept apart from the component so they can be tested.

import QRCode from 'qrcode'

export const DEFAULT_RELAY_URL = 'wss://relay.cryopilot.org'
const LOOPBACK = new Set(['127.0.0.1', 'localhost', '[::1]'])

/** {label, dot} for the relay connection; dot is a StatusDot state. */
export function connectionLabel(status) {
  if (!status?.enabled) return { label: 'Off', dot: null }
  switch (status.state) {
    case 'connected': {
      const phones = status.connected_clients || 0
      return { label: phones ? `Connected · ${phones} ${phones === 1 ? 'iPhone' : 'iPhones'} online` : 'Connected to the relay', dot: 'completed' }
    }
    case 'connecting':
      return { label: 'Connecting to the relay…', dot: 'connecting' }
    case 'retrying':
      return { label: status.error ? `Not connected: ${status.error}` : 'Not connected. Trying again…', dot: 'error' }
    default:
      return { label: 'Starting…', dot: 'waiting' }
  }
}

/** Whole seconds left on a pairing code, from the server's expires_in and when the answer arrived. */
export function secondsLeft(expiresIn, receivedAt, now = Date.now()) {
  if (!Number.isFinite(expiresIn) || !Number.isFinite(receivedAt)) return 0
  return Math.max(0, Math.ceil(expiresIn - Math.max(0, now - receivedAt) / 1000))
}

/** "4:05" */
export function formatCountdown(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0))
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

/** Share of the pairing code's lifetime still left, from 0 to 1, for the countdown bar. */
export function remainingFraction(left, total) {
  if (!Number.isFinite(left) || !Number.isFinite(total) || total <= 0) return 0
  return Math.min(1, Math.max(0, left / total))
}

/** "3c3d c277 1091 34cb": the first 16 characters of the machine ID in groups of four, easy to compare by eye. */
export function machineIdGroups(machineId) {
  return (String(machineId || '').slice(0, 16).match(/.{1,4}/g) || []).join(' ')
}

/** An error message for a relay address, or '' when the server would accept it. */
export function relayUrlProblem(value) {
  const text = String(value || '').trim()
  if (!text) return ''
  const authority = text.split('/')[2]
  if (!/^wss?:\/\//i.test(text) || /[\s\\?#]/.test(text) || !authority || /[@%]|:$/.test(authority)) {
    return 'Enter an address such as wss://relay.cryopilot.org.'
  }
  let url
  try {
    url = new URL(text)
  } catch {
    return 'Enter an address such as wss://relay.cryopilot.org.'
  }
  if (!url.hostname || url.port === '0') return 'Enter an address such as wss://relay.cryopilot.org.'
  // URL normalizes 127.1 and numeric hosts. The server requires literal loopback names.
  const host = authority.replace(/:\d+$/, '').toLowerCase()
  if (url.protocol === 'ws:' && !LOOPBACK.has(host)) return 'Use wss://. Only a relay on this computer may use ws://.'
  return ''
}

/** True when the saved relay is not CryoPilot's own, so the screen can say which one it uses. */
export function isCustomRelay(url) {
  const text = String(url || '').trim().replace(/\/+$/, '').toLowerCase()
  return Boolean(text) && text !== DEFAULT_RELAY_URL
}

/** "relay.lab.example:8443" from "wss://relay.lab.example:8443/path", for the short custom-relay note. */
export function relayHost(url) {
  const text = String(url || '').trim()
  return text.split('/')[2] || text
}

/** An error message for a relay access token, or '' when the server would accept it (printable ASCII). */
export function accessTokenProblem(value) {
  return /^[\x20-\x7e]*$/.test(String(value || '').trim()) ? '' : 'Use only letters, digits, and printable symbols.'
}

/** Keep a four-module white quiet zone inside the SVG, independent of the app theme. */
export async function pairingImage(uri) {
  const svg = await QRCode.toString(uri, {
    type: 'svg',
    margin: 4,
    errorCorrectionLevel: 'M',
    color: { dark: '#000000', light: '#ffffff' },
  })
  // Fractional module widths blur the edges in Chrome even with crispEdges.
  const modules = Number(svg.match(/viewBox="0 0 (\d+) /)?.[1])
  const size = modules ? modules * Math.max(1, Math.floor(224 / modules)) : 224
  return { src: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`, size }
}

/** One request at a time. Closing Settings or changing the configuration aborts the pending fetch. */
export function pollRemoteStatus(load, onStatus, onError, delay = 2000) {
  const controller = new AbortController()
  const { signal } = controller
  let timer
  async function poll() {
    try {
      const status = await load(signal)
      if (!signal.aborted) onStatus(status)
    } catch (error) {
      if (!signal.aborted) onError(error)
    }
    if (!signal.aborted) timer = setTimeout(poll, delay)
  }
  poll()
  return () => {
    clearTimeout(timer)
    controller.abort()
  }
}
