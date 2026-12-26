// Full-page shell for the screens before the workspace: the access link, the
// license, first-run setup, and signing in again. Also the layout of one
// setup step, with its title, content, and Back/Continue footer, and the
// entrance motion they share (see "Motion" in styles.css).
import { useEffect, useState } from 'react'
import { cx } from '../../lib/cx'
import { Button, Details } from '../../components/ui'

/** Long enough for the last staggered part to settle; then later remounts appear in place. */
const ENTRANCE_MS = 1100

/** True while a freshly mounted screen or step plays its entrance. */
function useEntering() {
  const [entering, setEntering] = useState(true)
  useEffect(() => {
    const timer = setTimeout(() => setEntering(false), ENTRANCE_MS)
    return () => clearTimeout(timer)
  }, [])
  return entering
}

/** Style for an element with the `enter` class: its place in the entrance sequence. */
export const order = (i) => ({ '--i': i })

export function SetupPage({ children, width = 'max-w-[520px]', centered = false }) {
  const entering = useEntering()
  return (
    <div className="h-full overflow-y-auto bg-canvas text-fg" data-entering={entering || undefined}>
      <div className={cx('mx-auto flex min-h-full w-full flex-col px-6 py-12 sm:py-20', centered && 'justify-center', width)}>{children}</div>
    </div>
  )
}

/**
 * One setup step's entrance. Key it by the step so each step mounts fresh:
 * it slides in from the side it came from (`direction` 'forward' or 'back'),
 * or rises when there is none. `offset` waits for parts of the page above it.
 */
export function StepTransition({ direction, offset = 0, children }) {
  const entering = useEntering()
  return (
    <div
      className="flex flex-1 flex-col"
      data-entering={entering || undefined}
      data-direction={direction || undefined}
      style={{ '--enter-offset': offset }}
    >
      {children}
    </div>
  )
}

/** Inline code in setup copy, e.g. a command to run. */
export function Code({ children }) {
  return <code className="rounded border border-line bg-subtle px-1 py-px font-mono text-[12px] text-fg">{children}</code>
}

// ------------------------------------------------------------ setup steps
/**
 * One setup step. `details` shows on hover beside the title, for what does not
 * need to be on the page; `mark` is an optional emblem above the title.
 */
export function StepLayout({ title, description, details, mark, children, footer }) {
  return (
    <section className="mt-12 flex flex-1 flex-col">
      {mark ? (
        <div className="enter mb-5" style={order(0)}>
          {mark}
        </div>
      ) : null}
      <h1 className="enter flex items-center gap-2 text-xl font-semibold tracking-[-0.02em]" style={order(0)}>
        {title}
        <Details label={`More about ${title}`} side="bottom">
          {details}
        </Details>
      </h1>
      {description ? (
        <p className="enter mt-1.5 text-sm text-muted text-pretty" style={order(1)}>
          {description}
        </p>
      ) : null}
      <div className="enter mt-7" style={order(2)}>
        {children}
      </div>
      <div className="enter mt-10 flex items-center gap-2" style={order(3)}>
        {footer}
      </div>
    </section>
  )
}

export function StepFooter({ onBack, onSkip, skipLabel = 'Skip for now', primaryLabel = 'Continue', onPrimary, busy = false, primaryType = 'button', disabled = false }) {
  return (
    <>
      {onBack ? (
        <Button variant="ghost" onClick={onBack} disabled={busy}>
          Back
        </Button>
      ) : null}
      <span className="flex-1" />
      {onSkip ? (
        <Button variant="ghost" onClick={onSkip} disabled={busy}>
          {skipLabel}
        </Button>
      ) : null}
      <Button type={primaryType} disabled={disabled} variant="primary" loading={busy} onClick={primaryType === 'submit' ? undefined : onPrimary}>
        {primaryLabel}
      </Button>
    </>
  )
}
