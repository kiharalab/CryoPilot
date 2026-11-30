import { cx } from '../lib/cx'
import { LiveMark } from '../features/mascot/Mascot'

export { BrandMark } from '../features/mascot/Mark'

/** The CryoPilot name with its mark. The mark is the mascot: it comes alive while an agent works. */
export function Wordmark({ className }) {
  return (
    <span className={cx('inline-flex items-center gap-2.5 font-semibold tracking-[-0.015em] text-fg', className)}>
      <LiveMark size={36} />
      CryoPilot
    </span>
  )
}
