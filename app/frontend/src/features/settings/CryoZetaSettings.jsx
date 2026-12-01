// Settings > Modeling > CryoZeta: where the modeling agent's CryoZeta jobs run.
// The Kihara Lab EM server is the default (its sign-in is under Accounts). New jobs
// can instead run on a CryoZeta installation on this computer, or on another
// computer reached over SSH: MSAs come from a ColabFold server, and each job takes
// one free GPU from the allowed ones.
import { useCallback, useEffect, useState } from 'react'
import { CircleCheck, CircleX, RefreshCw } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { useApp } from '../../store/app'
import { Button, Input, Segmented } from '../../components/ui'
import { SettingsGroup, SettingsRow, useSaveSettings } from './controls'
import { CryoZetaSetupGuide } from './CryoZetaSetupGuide'

const DEFAULT_MSA_SERVER = 'https://api.colabfold.com'
const DEFAULT_WORKDIR = '~/.cryopilot/cryozeta_remote'
const DEFAULT_PYTHON = 'python3'

const MODES = [
  { value: 'server', label: 'EM server' },
  { value: 'local', label: 'This computer' },
  { value: 'remote', label: 'Over SSH' },
]

const MODE_TEXT = {
  server: ['Jobs go to the Kihara Lab EM server.', 'The EM server sign-in is under Accounts.'],
  local: [
    'New jobs run on the CryoZeta installation below.',
    'A job keeps running when the session that started it stops. Its files are in the cryozeta_jobs folder of the modeling workspace.',
  ],
  remote: [
    'New jobs run on another computer that this one reaches over SSH.',
    'A job keeps running there when the session that started it stops. Only the models and logs come back, into the cryozeta_jobs folder of the modeling workspace.',
  ],
}

function gigabytes(megabytes) {
  return `${Math.round(megabytes / 1024)} GB`
}

function updateCryozeta(fields) {
  const current = useApp.getState().setup
  if (current?.cryozeta) useApp.getState().setSetup({ ...current, cryozeta: { ...current.cryozeta, ...fields } })
}

/** A text setting saved when the field loses focus or Enter is pressed. */
function useCommittedText(saved, fallback, onCommit) {
  const [value, setValue] = useState(saved || fallback)
  useEffect(() => setValue(saved || fallback), [saved, fallback])
  const commit = () => {
    const next = value.trim()
    if (next === (saved || fallback)) return
    onCommit(next, () => setValue(saved || fallback))
  }
  const props = {
    value,
    onChange: (event) => setValue(event.target.value),
    onBlur: commit,
    onKeyDown: (event) => {
      if (event.key === 'Enter') event.currentTarget.blur()
    },
    spellCheck: false,
    autoComplete: 'off',
  }
  return props
}

function CheckResult({ result, readyText, error }) {
  return (
    <>
      {result ? (
        result.ok ? (
          <p className="flex items-center gap-1.5 text-sm text-fg">
            <CircleCheck size={15} strokeWidth={1.75} className="shrink-0 text-success" />
            {readyText}
            {result.environments?.length ? ` (pixi environments: ${result.environments.join(', ')})` : ''}.
          </p>
        ) : (
          <ul className="space-y-1">
            {result.problems.map((problem) => (
              <li key={problem} className="flex items-start gap-1.5 text-sm text-fg">
                <CircleX size={15} strokeWidth={1.75} className="mt-0.5 shrink-0 text-danger" />
                <span className="min-w-0 break-words">{problem}</span>
              </li>
            ))}
          </ul>
        )
      ) : null}
      {error ? <p className="text-sm text-danger">{error}</p> : null}
    </>
  )
}

function GpuPicker({ gpus, allowed, onChange, checking, where }) {
  if (gpus == null) {
    return <p className="text-sm text-muted">{checking ? 'Looking for GPUs…' : 'Click Check to list the GPUs.'}</p>
  }
  if (gpus.length === 0) return <p className="text-sm text-muted">nvidia-smi found no NVIDIA GPU {where}.</p>
  const toggle = (index) =>
    onChange(allowed.includes(index) ? allowed.filter((gpu) => gpu !== index) : [...allowed, index].sort((a, b) => a - b))
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label="GPUs CryoZeta may use">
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

const GPU_DETAILS =
  'Each job takes one of these when it has about 30 GB free and no other CryoZeta job from CryoPilot runs on it. A GPU that shares the system memory, as on a DGX Spark, counts the system’s free memory.'

function LocalSettings({ cryozeta, save }) {
  const [gpus, setGpus] = useState(null)
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState(null)

  // The check reads the saved folder and lists the GPUs; it runs nothing on them.
  const check = useCallback(async () => {
    setChecking(true)
    setCheckError(null)
    try {
      const { gpus: found, ...installation } = await api.checkLocalCryozeta()
      setGpus(found || [])
      const mode = useApp.getState().setup?.cryozeta?.mode
      updateCryozeta({ local: installation, ...(mode === 'local' ? { ready: installation.ok } : {}) })
    } catch (err) {
      setCheckError(err.message)
    } finally {
      setChecking(false)
    }
  }, [])

  useEffect(() => {
    if (gpus === null && !checking) check()
  }, [gpus, checking, check])

  const path = useCommittedText(cryozeta.local_path, '', (value) => save({ cryozeta: { local_path: value } }).then(check, () => {}))

  return (
    <>
      <SettingsRow
        title="CryoZeta folder"
        description="The folder of a CryoZeta checkout."
        details="Run its setup first (pixi run setup), which also downloads the model weights into assets/. CryoZeta needs pixi 0.84.2 or newer; set CRYOZETA_PIXI to choose one."
        htmlFor="settings-cryozeta-path"
        stacked
      >
        <div className="flex gap-2">
          <Input id="settings-cryozeta-path" mono className="min-w-0 flex-1" placeholder="/path/to/CryoZeta" {...path} />
          <Button icon={RefreshCw} loading={checking} onClick={check}>
            Check
          </Button>
        </div>
        <CheckResult result={cryozeta.local} readyText="CryoZeta is ready" error={checkError} />
      </SettingsRow>

      <SettingsRow title="GPUs CryoZeta may use" description="With none chosen, any GPU can be used." details={GPU_DETAILS} stacked>
        <GpuPicker
          gpus={gpus}
          allowed={cryozeta.local_gpus || []}
          onChange={(next) => save({ cryozeta: { local_gpus: next } }).catch(() => {})}
          checking={checking}
          where="on this computer"
        />
      </SettingsRow>
    </>
  )
}

function RemoteSettings({ cryozeta, save }) {
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState(null)
  const result = cryozeta.remote

  // Connects over SSH, checks Python and the folder there, and lists that computer's GPUs.
  const check = useCallback(async () => {
    setChecking(true)
    setCheckError(null)
    try {
      const checked = await api.checkRemoteCryozeta()
      const mode = useApp.getState().setup?.cryozeta?.mode
      updateCryozeta({ remote: checked, ...(mode === 'remote' ? { ready: checked.ok } : {}) })
    } catch (err) {
      setCheckError(err.message)
    } finally {
      setChecking(false)
    }
  }, [])

  // Saving a field that the check depends on clears the old result; check again when both are set.
  const saveAndCheck = (fields) =>
    save({ cryozeta: fields }).then((setup) => {
      const saved = setup?.cryozeta || useApp.getState().setup?.cryozeta
      if (saved?.remote_host && saved?.remote_path) check()
    })
  const host = useCommittedText(cryozeta.remote_host, '', (value, undo) => saveAndCheck({ remote_host: value }).catch(undo))
  const path = useCommittedText(cryozeta.remote_path, '', (value, undo) => saveAndCheck({ remote_path: value }).catch(undo))
  const python = useCommittedText(cryozeta.remote_python, DEFAULT_PYTHON, (value, undo) =>
    saveAndCheck({ remote_python: value }).catch(undo),
  )
  const setup = useCommittedText(cryozeta.remote_setup, '', (value, undo) => saveAndCheck({ remote_setup: value }).catch(undo))
  const workdir = useCommittedText(cryozeta.remote_workdir, DEFAULT_WORKDIR, (value, undo) =>
    save({ cryozeta: { remote_workdir: value } }).catch(undo),
  )
  const where = result?.host ? `on ${result.host}` : 'on that computer'
  const readyText = result?.host
    ? `CryoZeta is ready on ${result.host}${result.machine ? `, ${result.machine}` : ''}${result.python ? ` with Python ${result.python}` : ''}`
    : 'CryoZeta is ready'

  return (
    <>
      <SettingsRow
        title="SSH host"
        description="The computer to run CryoZeta on."
        details="Anything ssh accepts: a name from ~/.ssh/config, user@host, or ssh://user@host:port. CryoPilot connects with an SSH key only and never asks for a password, so `ssh` to this host must work on this computer without a prompt, and its host key must already be accepted. That computer needs CryoZeta, an NVIDIA GPU, Python 3.9 or newer, and access to the MSA server; nothing else is installed there."
        htmlFor="settings-cryozeta-host"
        stacked
      >
        <Input id="settings-cryozeta-host" mono placeholder="user@gpu-server" {...host} />
      </SettingsRow>

      <SettingsRow
        title="CryoZeta folder on that computer"
        description="The folder of a CryoZeta checkout there."
        details="Run its setup on that computer first (pixi run setup), which also downloads the model weights into assets/. CryoZeta needs pixi 0.84.2 or newer there."
        htmlFor="settings-cryozeta-remote-path"
        stacked
      >
        <div className="flex gap-2">
          <Input id="settings-cryozeta-remote-path" mono className="min-w-0 flex-1" placeholder="~/CryoZeta" {...path} />
          <Button icon={RefreshCw} loading={checking} disabled={!cryozeta.remote_host} onClick={check}>
            Check
          </Button>
        </div>
        <CheckResult result={result} readyText={readyText} error={checkError} />
        {result && result.connected === false ? (
          <div>
            <CryoZetaSetupGuide tab="remote" host={cryozeta.remote_host} label="How to set up an SSH key" variant="ghost" size="sm" />
          </div>
        ) : null}
      </SettingsRow>

      <SettingsRow title="GPUs CryoZeta may use" description="With none chosen, any GPU there can be used." details={GPU_DETAILS} stacked>
        <GpuPicker
          gpus={result?.connected ? result.gpus || [] : null}
          allowed={cryozeta.remote_gpus || []}
          onChange={(next) => save({ cryozeta: { remote_gpus: next } }).catch(() => {})}
          checking={checking}
          where={where}
        />
      </SettingsRow>

      <SettingsRow
        title="Work folder on that computer"
        description="Where the jobs' files are kept there."
        details="Each job has its own folder here, with the MSAs, CryoZeta's output and its logs. Remove old jobs when you no longer need them."
        htmlFor="settings-cryozeta-workdir"
        stacked
      >
        <Input id="settings-cryozeta-workdir" mono {...workdir} />
      </SettingsRow>

      <SettingsRow
        title="Python on that computer"
        description="The command that runs Python 3.9 or newer there."
        details="CryoPilot sends its small job runner, which needs only Python's standard library, over the same SSH connection."
        htmlFor="settings-cryozeta-python"
        stacked
      >
        <Input id="settings-cryozeta-python" mono {...python} />
      </SettingsRow>

      <SettingsRow
        title="Setup command"
        description="Optional. Runs on that computer before each command."
        details="For a computer that needs its environment prepared first, for example source ~/cryozeta-env.sh. It runs in the shell that ssh starts there, which often does not read your login files, so use full paths. CryoZeta runs in the environment it makes."
        htmlFor="settings-cryozeta-setup"
        stacked
      >
        <Input id="settings-cryozeta-setup" mono placeholder="source ~/cryozeta-env.sh" {...setup} />
      </SettingsRow>
    </>
  )
}

export function CryoZetaSettings() {
  const cryozeta = useApp((state) => state.setup?.cryozeta) || {}
  const save = useSaveSettings()
  const mode = cryozeta.mode || 'server'
  const msaServer = useCommittedText(cryozeta.msa_server, DEFAULT_MSA_SERVER, (value, undo) =>
    save({ cryozeta: { msa_server: value.replace(/\/+$/, '') } }).catch(undo),
  )

  return (
    <SettingsGroup
      title="CryoZeta"
      description="Where the modeling agent's CryoZeta jobs run."
      details="The tools and the agent work the same way in every place. A job already submitted finishes where it started."
    >
      <SettingsRow title="Run CryoZeta on" description={MODE_TEXT[mode][0]} details={MODE_TEXT[mode][1]}>
        <Segmented
          ariaLabel="Run CryoZeta on"
          value={mode}
          options={MODES}
          onChange={(next) => next !== mode && save({ cryozeta: { mode: next } }).catch(() => {})}
        />
      </SettingsRow>

      <SettingsRow
        title="Setup guide"
        description="How to install CryoZeta on this computer or on another one, with the SSH key that needs."
      >
        <CryoZetaSetupGuide tab={mode === 'remote' ? 'remote' : 'local'} host={cryozeta.remote_host} label="Open" />
      </SettingsRow>

      {mode === 'local' ? <LocalSettings cryozeta={cryozeta} save={save} /> : null}
      {mode === 'remote' ? <RemoteSettings cryozeta={cryozeta} save={save} /> : null}

      {mode !== 'server' ? (
        <SettingsRow
          title="MSA server"
          description="The ColabFold server that builds the sequence alignments."
          details="The default is the public ColabFold MMseqs2 server; your lab may run its own. The protein sequences of each job go to this server, from the computer that runs the job."
          htmlFor="settings-cryozeta-msa"
          stacked
        >
          <Input id="settings-cryozeta-msa" mono {...msaServer} />
        </SettingsRow>
      ) : null}
    </SettingsGroup>
  )
}
