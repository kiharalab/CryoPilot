import { Button, Field, Input, Segmented, Switch } from '../../components/ui'
import { gib } from '../../lib/format'
import { cx } from '../../lib/cx'
import { localPreset, selectedDevices } from './localModels'

const modes = [{ value: 'connect', label: 'Existing server' }, { value: 'managed', label: 'Managed by CryoPilot' }]

export function DeviceLine({ gpu, selected }) {
  const { memory_mb: total, used_mb: used } = gpu
  const name = gpu.name.replace(/^NVIDIA /, '').replace(/ (Max-Q )?Workstation Edition$/, '')
  return (
    <div className="min-w-0 flex-1">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
        <span className="text-sm text-fg"><span className="mr-2 text-xs text-muted">GPU {gpu.index}</span> {name}</span>
        <span className="text-xs tabular-nums text-muted">
          {total && used != null ? `${gib(Math.max(0, total - used) * 2 ** 20)} free of ${gib(total * 2 ** 20)}` : 'Memory unavailable'}
        </span>
      </div>
      {total > 0 && used != null && (
        <div className="mt-2 h-1 overflow-hidden rounded-full bg-line">
          <div className={cx('h-full rounded-full', selected ? 'bg-accent' : 'bg-faint')} style={{ width: Math.min(100, used * 100 / total) + '%' }} />
        </div>
      )}
    </div>
  )
}

export function LocalRuntime({ info, draft, setDraft, busy, run }) {
  const cfg = draft ?? info.settings
  const { running, restricted } = info
  const locked = !!busy || !!info.download.active
  const edit = (patch) => setDraft({ ...cfg, ...patch })
  const preset = localPreset(selectedDevices({ ...info, settings: cfg }))
  const number = (field, label, min, max, step = 1) => (
    <Field label={label} htmlFor={'ollama-' + field}>
      <Input type="number" id={'ollama-' + field} min={min} max={max} step={step} value={cfg[field]}
        disabled={locked || (field === 'port' && running)}
        onChange={(e) => edit({ [field]: e.target.value === '' ? '' : Number(e.target.value) })} />
    </Field>
  )
  return (
    <div className="space-y-5">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">Server</h3>
          {running ? <div className="flex items-center gap-3 text-xs text-muted">Managed by CryoPilot
            <Button size="sm" disabled={locked} loading={busy === 'stop'} onClick={() => run('stop')}>Stop server</Button>
          </div> : <Segmented ariaLabel="Ollama server" size="sm" value={cfg.managed ? 'managed' : 'connect'}
            options={modes.map((option) => ({ ...option, disabled: locked }))}
            onChange={(mode) => edit({ managed: mode === 'managed', gpus: [], models_dir: '', port: mode === 'managed' ? 11435 : 11434 })} />}
        </div>
        <div className={cx('grid gap-3', cfg.managed && '@[390px]:grid-cols-[6rem_1fr]')}>
          {number('port', 'Port', 1024, 65535)}
          {cfg.managed && (
            <Field label="Model directory on the host" htmlFor="ollama-folder">
              <Input id="ollama-folder" mono placeholder={info.default_dir} value={cfg.models_dir} disabled={locked || running}
                onChange={(event) => edit({ models_dir: event.target.value })} />
            </Field>
          )}
        </div>
        <div className="flex items-center justify-between gap-3 text-sm">
          <span>CPU only</span>
          <Switch label="CPU only" checked={cfg.cpu} disabled={locked || running} onCheckedChange={(cpu) => edit({ cpu, gpus: [] })} />
        </div>
        {!cfg.cpu && (
          <div className="space-y-2">
            <p className="text-xs text-muted">{!cfg.managed ? 'The existing server controls GPU selection.' :
              restricted ? 'The host controls GPU access.' : !info.gpus.length ? 'No NVIDIA GPUs detected. Ollama will choose the device.' :
              'Select GPUs, or leave all unselected for automatic placement.'}</p>
            {cfg.managed && !restricted && info.gpus.map((gpu) => {
              const selected = cfg.gpus.includes(gpu.index)
              return (
                <button type="button" key={gpu.index} aria-pressed={selected} disabled={locked || running}
                  className={cx('flex w-full items-center gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors',
                    selected ? 'border-accent bg-accent-soft' : 'border-line enabled:hover:bg-hover')}
                  onClick={() => edit({ gpus: selected ? cfg.gpus.filter((id) => id !== gpu.index) : [...cfg.gpus, gpu.index] })}>
                  <DeviceLine gpu={gpu} selected={selected} />
                </button>
              )
            })}
          </div>
        )}
        {running && <p className="text-xs text-muted">Stop Ollama to change the port, directory or hardware.</p>}
      </div>
      <div className="space-y-3 border-t border-line pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">Generation</h3>
          {preset && cfg.context !== preset.context && (
            <Button variant="ghost" size="xs" disabled={locked} onClick={() => edit({ context: preset.context, output: Math.min(cfg.output, preset.context / 2) })}>
              Use {preset.context / 1024}K context
            </Button>
          )}
        </div>
        <div className="grid grid-cols-2 gap-3 @[440px]:grid-cols-3">
          {number('context', 'Context tokens', 4096, 1048576)}
          {number('output', 'Output tokens', 64, 131072)}
          {number('keep_alive', 'Keep loaded (min)', 0, 1440)}
          {number('temperature', 'Temperature', 0, 2, 0.05)}
          {number('top_p', 'Top P', 0.01, 1, 0.01)}
          <div className="flex flex-col items-start gap-2 text-sm">
            <span>Thinking</span>
            <Switch label="Thinking" disabled={locked} checked={cfg.thinking} onCheckedChange={(thinking) => edit({ thinking })} />
          </div>
        </div>
      </div>
      {draft && (
        <div className="sticky bottom-0 flex flex-wrap items-center justify-end gap-2 border-t border-line bg-elevated py-3">
          <p className="mr-auto text-xs text-muted">Applies on start or resume.</p>
          <Button size="sm" variant="ghost" disabled={locked} onClick={() => setDraft(null)}>Discard</Button>
          <Button size="sm" variant="primary" disabled={locked} loading={busy === 'save'} onClick={() => run('save')}>Save settings</Button>
        </div>
      )}
    </div>
  )
}
