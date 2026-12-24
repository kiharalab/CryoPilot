import { useEffect, useState } from 'react'
import { Download, RefreshCw } from 'lucide-react'
import { Button, IconButton, Input, Segmented, Select } from '../../components/ui'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { gib } from '../../lib/format'
import { useApp } from '../../store/app'
import { useSaveSettings } from './controls'
import { DeviceLine, LocalRuntime } from './LocalRuntime'
import { localFamilies, localPreset, modelLabel, selectedDevices } from './localModels'

const sections = [
  { value: 'installed', label: 'Installed' },
  { value: 'discover', label: 'Discover' },
  { value: 'runtime', label: 'Runtime' },
]

function InstalledModel({ model, loaded, test, setup, busy, locked, run, onboarding }) {
  const { name, size, details } = model
  const id = 'ollama/' + name
  const added = setup.my_models.includes(id)
  const chosen = added && setup.defaults.reconstruction_model === id && setup.defaults.modeling_model === id
  const action = added || onboarding ? 'default' : 'add'
  const vram = loaded?.size_vram
  return (
    <div className="py-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="min-w-0 flex-1 basis-48">
          <div className="flex flex-wrap items-center gap-2">
            <h3 title={name} className="min-w-0 truncate text-sm font-medium text-fg">{modelLabel(id)}</h3>
          </div>
          <p className="mt-1 text-xs tabular-nums text-muted">
            {[gib(size), details?.quantization_level, !added && 'Not in picker'].filter(Boolean).join(' · ')}
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          <Button variant="ghost" size="sm" aria-label={`Test ${name}`} disabled={locked} loading={busy === 'test' + name} onClick={() => run('test', name)}>Test</Button>
          {chosen ? (
            <span className="w-28 text-center text-xs font-medium text-accent-text">Default for both</span>
          ) : (
            <Button size="sm" className="w-28" disabled={locked} loading={busy === action + name} onClick={() => run(action, name)}
              title={action === 'default' ? 'Set as the default for both agents' : 'Show this model when starting a session'}>
              {action === 'default' ? 'Set default' : 'Add to picker'}
            </Button>
          )}
        </div>
      </div>
      {loaded && (
        <div className="mt-2 flex flex-wrap items-center gap-x-2 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5 text-success"><span className="size-1.5 rounded-full bg-current" />Loaded</span>
          {vram > 0 && <span>{loaded.measured ? '' : '≈'}{gib(vram)} VRAM</span>}
          {loaded.context_length > 0 && <span>{loaded.context_length.toLocaleString()} context</span>}
          <Button size="xs" variant="ghost" disabled={locked} onClick={() => run('unload', name)}>Unload</Button>
        </div>
      )}
      {test && (
        <p role="status" className="mt-2 text-xs text-muted">
          <span className={test.tool_verified ? 'text-success' : 'text-warning'}>{test.tool_verified ? 'Tool call verified' : 'No valid tool call returned'}</span>
          {test.tokens_per_second > 0 && ` · ${test.tokens_per_second.toFixed(1)} tok/s`}
          {` · ${test.usage.input_tokens} in / ${test.usage.output_tokens} out`}
          {test.capabilities.includes('vision') && ' · Vision'}
        </p>
      )}
    </div>
  )
}

function Family({ family, installed, preset, locked, run, showInstalled }) {
  const [choice, setChoice] = useState('')
  const { name, variants } = family
  const [tag, size, gb] = variants.find(([key]) => key === (choice || preset?.model))
    || variants.find(([key]) => installed.some((m) => m.name === key)) || variants[0]
  const local = installed.find((model) => model.name === tag)
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 py-3">
      <div className="min-w-32 flex-1">
        <h3 className="text-sm font-medium text-fg">{name}</h3>
        <p className="mt-0.5 text-xs text-muted" title={tag}>{local ? gib(local.size) + ' on disk' : `≈${gb} GB download`}</p>
      </div>
      <div className="flex items-center gap-3">
        {variants.length > 1 ? (
          <Select aria-label={`${name} size`} className="!w-24" value={tag} onChange={(e) => setChoice(e.target.value)}>
            {variants.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </Select>
        ) : <span className="w-24 px-3 text-sm text-muted">{size}</span>}
        {local
          ? <Button size="sm" variant="ghost" className="w-28" onClick={showInstalled}>Installed</Button>
          : <Button size="sm" className="w-28" icon={Download} disabled={locked} aria-label={`Download ${tag}`} onClick={() => run('pull', tag)}>Download</Button>}
      </div>
    </div>
  )
}

function Discover({ info, preset, locked, run, showInstalled, clearError }) {
  const [tag, setTag] = useState('')
  return (
    <div>
      <p className="mb-1 text-sm text-muted">
        {preset ? <>Based on free VRAM, try <span className="font-medium text-fg">{modelLabel('ollama/' + preset.model)}</span> at {preset.context / 1024}K context.</>
          : 'Choose a model size. Longer contexts need more memory.'}
      </p>
      <div className="divide-y divide-line">
        {localFamilies.map((family) => <Family key={family.name} family={family} installed={info.models} {...{ preset, locked, run, showInstalled }} />)}
      </div>
      <form className="border-t border-line pt-3" onSubmit={(e) => {
        e.preventDefault()
        if (!locked && tag.trim()) run('pull', tag.trim().replace(/^ollama\//, ''))
      }}>
        <label htmlFor="ollama-tag" className="text-sm font-medium">Download by tag</label>
        <div className="mt-2 flex items-center gap-2">
          <Input id="ollama-tag" className="min-w-0 flex-1" value={tag} onChange={(e) => { clearError(); setTag(e.target.value) }}
            aria-label="Ollama model tag" placeholder="Enter a local model tag" spellCheck={false} />
          <Button type="submit" size="sm" icon={Download} disabled={locked || !tag.trim()}>Download</Button>
        </div>
        <p className="mt-1.5 text-xs text-muted">Both agents require tool calling. Image inputs also require vision.</p>
      </form>
    </div>
  )
}

export function LocalModelsSection({ onboarding = false }) {
  const setup = useApp((state) => state.setup)
  const save = useSaveSettings()
  const [info, setInfo] = useState(null)
  const [draft, setDraft] = useState(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [test, setTest] = useState(null)
  const [section, setSection] = useState(null)
  const cfg = draft ?? info?.settings
  const starting = info?.running && !info.version
  const pulling = info?.download.active
  const page = section || (!info?.version ? 'runtime' : info.models.length ? 'installed' : 'discover')

  useEffect(() => {
    if (busy || (info && !starting && !pulling)) return
    let active = true
    const timer = setTimeout(async () => {
      try {
        const next = await api.ollama()
        if (active) setInfo(next)
      } catch (err) {
        if (active) setError(err.message)
      }
    }, info ? 2000 : 0)
    return () => { active = false; clearTimeout(timer) }
  }, [busy, info, starting, pulling])

  async function run(action, name = '') {
    setBusy(action + name)
    setError('')
    if (action !== 'refresh') setTest(null)
    try {
      if (action === 'save' || (action === 'start' && draft)) {
        await api.saveOllama(cfg)
        setInfo({ ...info, settings: cfg, version: null, error: '' })
        setDraft(null)
      }
      if (action === 'add' || action === 'default') {
        await api.ollamaAction('check', name)
        const id = 'ollama/' + name
        await save({
          my_models: [...new Set([...setup.my_models, id])],
          ...(action === 'default' && { defaults: { reconstruction_model: id, modeling_model: id } }),
        })
      } else if (action !== 'save' && action !== 'refresh') {
        const result = await api.ollamaAction(action, name)
        if (action === 'test') setTest({ ...result, name })
        if (action === 'start') setSection(null)
      }
      setInfo(await api.ollama())
    } catch (err) {
      const detail = err.data?.detail?.[0]
      const field = detail?.loc?.[1]
      setError(detail?.msg ? [field, detail.msg.replace(/^Value error, /, '')].filter(Boolean).join(' · ') : err.message)
    } finally {
      setBusy('')
    }
  }

  if (!info) return error
    ? <div role="alert">{error} <Button onClick={() => run('refresh')}>Retry</Button></div>
    : <div role="status" className="h-14 rounded-lg bg-subtle p-4 text-sm text-muted">Checking Ollama…</div>

  const { version, download } = info
  const locked = Boolean(busy || pulling)
  const devices = selectedDevices(info)
  const status = version ? `Ollama ${version}` : starting || busy === 'start' ? 'Starting Ollama…' : info.settings.managed ? 'Ollama stopped' : 'Ollama offline'
  const clearError = () => setError('')
  const changeSection = (next) => { clearError(); setSection(next) }
  const showInstalled = () => changeSection('installed')
  return (
    <div className="@container space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented ariaLabel="Local model views" value={page} onChange={changeSection} options={sections} size="sm" className="mr-auto" />
        <div role="status" className="flex items-center gap-2 text-xs">
          <span className={cx('size-2 rounded-full', version ? 'bg-success' : 'bg-faint')} />
          <span className="font-medium">{status}</span>
          <span className="text-muted">Port {info.settings.port}</span>
        </div>
        <IconButton icon={RefreshCw} label="Refresh Ollama" disabled={!!busy} onClick={() => run('refresh')} />
      </div>
      {!version && !starting && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-muted">
          <p className="min-w-40 flex-1">
            {!info.installed && <><a href="https://ollama.com/download" target="_blank" rel="noreferrer" className="text-accent-text hover:underline">Install Ollama</a> on the CryoPilot host. </>}
            {cfg.managed ? info.error || 'Start the server to use local models.' : 'Connect to Ollama or choose managed mode in Runtime.'}
          </p>
          {cfg.managed && info.installed && <Button variant="primary" size="sm" disabled={locked} onClick={() => run('start')}>{draft ? 'Save and start' : 'Start server'}</Button>}
        </div>
      )}
      {error && <p role="alert" className="break-words text-sm text-danger">{error}</p>}
      {draft && page !== 'runtime' && <button type="button" onClick={() => setSection('runtime')} className="block text-sm text-accent-text">Save or discard your runtime changes first.</button>}
      {download.model && (pulling || download.error || page === 'discover') && (
        <div role="status" className="rounded-lg bg-subtle px-3 py-2 text-xs text-muted">
          <div className="flex items-center justify-between gap-2">
            <span className="break-words">{modelLabel('ollama/' + download.model)} · {download.error || download.status}</span>
            {pulling && <Button size="xs" disabled={!!busy} onClick={() => run('cancel')}>Cancel</Button>}
            {download.status === 'Downloaded' && <Button size="xs" onClick={showInstalled}>View installed</Button>}
          </div>
          {pulling && download.total > 0 && <>
            <progress aria-label="Layer download progress" className="my-1.5 block h-1 w-full" value={download.completed || 0} max={download.total} />
            Current layer · {gib(download.completed || 0)} of {gib(download.total)}
          </>}
        </div>
      )}
      {page === 'runtime' && <LocalRuntime {...{ info, draft, busy, run }} setDraft={(next) => { clearError(); setDraft(next) }} />}
      {page === 'discover' && <Discover info={info} preset={localPreset(devices)} locked={locked || !!draft || !version} {...{ run, showInstalled, clearError }} />}
      {page === 'installed' && (
        <div>
          {devices.length > 0 && <div className="mb-1 space-y-3 rounded-xl bg-subtle px-3.5 py-3">
            {devices.map((gpu) => <DeviceLine key={gpu.index} gpu={gpu} selected />)}
          </div>}
          {!info.models.length && <div className="py-5 text-sm text-muted">
            {version ? 'No models installed on this host.' : 'Connect to Ollama to see installed models.'}
            <Button variant="ghost" size="sm" onClick={() => setSection(version ? 'discover' : 'runtime')}>{version ? 'Discover models' : 'Open runtime'}</Button>
          </div>}
          <div className="divide-y divide-line">
            {info.models.map((model) => (
              <InstalledModel key={model.name} model={model} setup={setup} locked={locked || !!draft}
                loaded={info.loaded.find((m) => m.name === model.name)} test={test?.name === model.name && test}
                {...{ busy, run, onboarding }} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
