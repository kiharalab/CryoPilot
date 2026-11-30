import { cx } from '../../lib/cx'
import markUrl from './mark.svg'

/** The CryoPilot mark as a still picture: the Purdue P drawn in the cells of a hexagonal EM grid. It is the same in both themes. */
export function BrandMark({ size = 20, className }) {
  return <img src={markUrl} width={size} height={size} alt="" aria-hidden draggable={false} className={cx('shrink-0 select-none', className)} />
}
