// The CryoPilot mascot on a canvas: the Purdue P or a small face in the hexagonal grid.
// Every change of state plays the engine's cell-by-cell transition.
import { useEffect, useRef, useState } from 'react'
import { cx } from '../../lib/cx'
import { isActiveState, sessionState } from '../../lib/format'
import { useApp } from '../../store/app'
import { S, mount } from './engine'
import { BrandMark } from './Mark'
import { useMascot } from './mood'

/**
 * state: 'logo' | 'idle' | 'thinking' | 'happy' | 'sad'. size: CSS pixels. from: the state to
 * start in, so that the first picture changes into `state` instead of appearing as it.
 * Below about 64 px it is drawn like the small mark (no empty mesh, heavier rim, cells that touch).
 */
export function Mascot({ state = 'logo', from, size = 40, className }) {
  const canvas = useRef(null)
  const mascot = useRef(null)
  const wanted = useRef(state)
  wanted.current = state

  useEffect(() => {
    const small = size < 64
    mascot.current = mount(canvas.current, {
      state: from || wanted.current,
      size,
      fps: 30,
      faint: !small,
      rim: small ? S * 0.035 : undefined,
      litGap: small ? -0.02 : undefined,
    })
    mascot.current.set(wanted.current)
    return () => {
      mascot.current.destroy()
      mascot.current = null
    }
  }, [size, from])

  useEffect(() => {
    mascot.current?.set(state)
  }, [state])

  return <canvas ref={canvas} aria-hidden className={cx('shrink-0', className)} style={{ width: size, height: size }} />
}

/**
 * The value, changed no more often than every `ms`. The working line moves between
 * waiting, thinking and writing within a second; the mascot's face should not flicker with it.
 */
export function useSettled(value, ms = 2000) {
  const [shown, setShown] = useState(value)
  const changedAt = useRef(0)
  useEffect(() => {
    if (value === shown) return undefined
    const wait = Math.max(0, changedAt.current + ms - Date.now())
    const timer = window.setTimeout(() => {
      changedAt.current = Date.now()
      setShown(value)
    }, wait)
    return () => window.clearTimeout(timer)
  }, [value, shown, ms])
  return shown
}

function anySessionWorking(state) {
  return (state.project?.sessions || []).some((session) => Boolean(session.runtime?.running) && isActiveState(sessionState(session)))
}

/**
 * The one mascot on the page: the mark beside the CryoPilot name. It is a still picture
 * while nothing runs. While the open session's agent works it thinks or watches, it smiles
 * for a few seconds when the turn completes, and it watches quietly while another session
 * of the project works.
 */
export function LiveMark({ size = 36, className }) {
  const mood = useMascot((state) => state.mood)
  const farewell = useMascot((state) => state.farewell)
  const working = useApp(anySessionWorking)
  const state = farewell === 'completed' ? 'happy' : farewell === 'error' ? 'sad' : mood || (working ? 'idle' : 'logo')

  // The canvas runs only while there is something to show, and for a moment after, so the face can change back into the P.
  const [awake, setAwake] = useState(state !== 'logo')
  useEffect(() => {
    if (state !== 'logo') {
      setAwake(true)
      return undefined
    }
    const timer = window.setTimeout(() => setAwake(false), 1600)
    return () => window.clearTimeout(timer)
  }, [state])

  return awake ? <Mascot state={state} from="logo" size={size} className={className} /> : <BrandMark size={size} className={className} />
}
