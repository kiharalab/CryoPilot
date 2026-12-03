// The GPUs of a computer as buttons to choose from, for the settings that limit
// which GPUs CryoZeta or RELION may use. With none chosen, any GPU can be used.
//   gpus: null before a check, else [{index, name, memory_mb, used_mb, unified}]
//   (memory_mb is null for a GPU that reports no memory of its own).
import { cx } from '../../lib/cx'
import { gigabytes } from '../../lib/format'

export function GpuPicker({ label, gpus, allowed, onChange, checking, where }) {
  if (gpus == null) {
    return <p className="text-sm text-muted">{checking ? 'Looking for GPUs…' : 'Click Check to list the GPUs.'}</p>
  }
  if (gpus.length === 0) return <p className="text-sm text-muted">nvidia-smi found no NVIDIA GPU {where}.</p>
  const toggle = (index) =>
    onChange(allowed.includes(index) ? allowed.filter((gpu) => gpu !== index) : [...allowed, index].sort((a, b) => a - b))
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label={label}>
      {gpus.map((gpu) => {
        const selected = allowed.includes(gpu.index)
        return (
          <button
            key={gpu.index}
            type="button"
            aria-pressed={selected}
            onClick={() => toggle(gpu.index)}
            className={cx(
              'rounded-lg border px-3 py-1.5 text-left text-sm transition-colors',
              selected ? 'border-accent bg-accent-soft text-fg' : 'border-line text-muted hover:border-line-strong hover:text-fg',
            )}
          >
            <span className="font-medium text-fg">GPU {gpu.index}</span> · {gpu.name} ·{' '}
            {gpu.memory_mb == null
              ? 'shares the system memory'
              : `${gigabytes(gpu.memory_mb - gpu.used_mb)} free of ${gigabytes(gpu.memory_mb)}${gpu.unified ? ', shared with the CPU' : ''}`}
          </button>
        )
      })}
    </div>
  )
}
