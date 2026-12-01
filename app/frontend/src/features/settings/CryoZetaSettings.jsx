// Settings > Modeling > CryoZeta: where the modeling agent's CryoZeta jobs run.
// The Kihara Lab EM server is the default (its sign-in is under Accounts). Turned
// on, new jobs run on a CryoZeta installation on this computer instead: MSAs come
// from a ColabFold server, and each job takes one free GPU from the allowed ones.
import { useCallback, useEffect, useState } from 'react'
import { CircleCheck, CircleX, RefreshCw } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { useApp } from '../../store/app'
import { Button, Input, Switch } from '../../components/ui'
import { SettingsGroup, SettingsRow, useSaveSettings } from './controls'

const DEFAULT_MSA_SERVER = 'https://api.colabfold.com'

function gigabytes(megabytes) {
  return `${Math.round(megabytes / 1024)} GB`
}

export function CryoZetaSettings() {
  const cryozeta = useApp((state) => state.setup?.cryozeta) || {}
  const save = useSaveSettings()
  const local = cryozeta.mode === 'local'
  const [path, setPath] = useState(cryozeta.local_path || '')
  const [server, setServer] = useState(cryozeta.msa_server || DEFAULT_MSA_SERVER)
  const [gpus, setGpus] = useState(null)
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState(null)

  useEffect(() => setPath(cryozeta.local_path || ''), [cryozeta.local_path])
  useEffect(() => setServer(cryozeta.msa_server || DEFAULT_MSA_SERVER), [cryozeta.msa_server])

  // The check reads the saved folder and lists the GPUs; it runs nothing on them.
  const check = useCallback(async () => {
    setChecking(true)
    setCheckError(null)
    try {
      const result = await api.checkLocalCryozeta()
      setGpus(result.gpus || [])
      const current = useApp.getState().setup
      if (current?.cryozeta) {
        const { gpus: _gpus, ...installation } = result
        useApp.getState().setSetup({ ...current, cryozeta: { ...current.cryozeta, local: installation, ready: current.cryozeta.mode === 'local' ? result.ok : current.cryozeta.ready } })
      }
    } catch (err) {
      setCheckError(err.message)
    } finally {
      setChecking(false)
    }
  }, [])

  useEffect(() => {
    if (local && gpus === null && !checking) check()
  }, [local, gpus, checking, check])

  const commitPath = () => {
    const value = path.trim()
    if (value === (cryozeta.local_path || '')) return
    save({ cryozeta: { local_path: value } }).then(check, () => {})
  }
  const commitServer = () => {
    const value = server.trim().replace(/\/+$/, '')
    if (value === (cryozeta.msa_server || DEFAULT_MSA_SERVER)) return
    save({ cryozeta: { msa_server: value } }).catch(() => setServer(cryozeta.msa_server || DEFAULT_MSA_SERVER))
  }
  const allowed = cryozeta.local_gpus || []
  const toggleGpu = (index) => {
    const next = allowed.includes(index) ? allowed.filter((gpu) => gpu !== index) : [...allowed, index].sort((a, b) => a - b)
    save({ cryozeta: { local_gpus: next } }).catch(() => {})
  }
  const installation = cryozeta.local

  return (
    <SettingsGroup
      title="CryoZeta"
      description="Where the modeling agent's CryoZeta jobs run."
      details="The tools and the agent work the same way in both places. A job already submitted finishes where it started."
    >
      <SettingsRow
        title="Run CryoZeta on this computer"
        description={local ? 'New jobs run on the CryoZeta installation below.' : 'Off: jobs go to the Kihara Lab EM server.'}
        details={
          local
            ? 'A local job keeps running when the session that started it stops. Its files are in the cryozeta_jobs folder of the modeling workspace.'
            : 'The EM server sign-in is under Accounts.'
        }
        htmlFor="settings-cryozeta-local"
      >
        <Switch
          id="settings-cryozeta-local"
          label="Run CryoZeta on this computer"
          checked={local}
          onCheckedChange={(checked) => save({ cryozeta: { mode: checked ? 'local' : 'server' } }).catch(() => {})}
        />
      </SettingsRow>

      {local ? (
        <>
          <SettingsRow
            title="CryoZeta folder"
            description="The folder of a CryoZeta checkout."
            details="Run its setup first (pixi run setup), which also downloads the model weights into assets/. CryoZeta needs pixi 0.84.2 or newer; set CRYOZETA_PIXI to choose one."
            htmlFor="settings-cryozeta-path"
            stacked
          >
            <div className="flex gap-2">
              <Input
                id="settings-cryozeta-path"
                mono
                className="min-w-0 flex-1"
                placeholder="/path/to/CryoZeta"
                value={path}
                onChange={(event) => setPath(event.target.value)}
                onBlur={commitPath}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') event.currentTarget.blur()
                }}
                spellCheck={false}
                autoComplete="off"
              />
              <Button icon={RefreshCw} loading={checking} onClick={check}>
                Check
              </Button>
            </div>
            {installation ? (
              installation.ok ? (
                <p className="flex items-center gap-1.5 text-sm text-fg">
                  <CircleCheck size={15} strokeWidth={1.75} className="shrink-0 text-success" />
                  CryoZeta is ready{installation.environments?.length ? ` (pixi environments: ${installation.environments.join(', ')})` : ''}.
                </p>
              ) : (
                <ul className="space-y-1">
                  {installation.problems.map((problem) => (
                    <li key={problem} className="flex items-start gap-1.5 text-sm text-fg">
                      <CircleX size={15} strokeWidth={1.75} className="mt-0.5 shrink-0 text-danger" />
                      <span>{problem}</span>
                    </li>
                  ))}
                </ul>
              )
            ) : null}
            {checkError ? <p className="text-sm text-danger">{checkError}</p> : null}
          </SettingsRow>

          <SettingsRow
            title="GPUs CryoZeta may use"
            description="With none chosen, any GPU can be used."
            details="Each job takes one of these when it has about 30 GB free and no other CryoZeta job runs on it. A GPU that shares the system memory, as on a DGX Spark, counts the system's free memory."
            stacked
          >
            {gpus === null ? (
              <p className="text-sm text-muted">{checking ? 'Looking for GPUs…' : 'Click Check to list the GPUs.'}</p>
            ) : gpus.length === 0 ? (
              <p className="text-sm text-muted">nvidia-smi found no NVIDIA GPU on this computer.</p>
            ) : (
              <div className="flex flex-wrap gap-2" role="group" aria-label="GPUs CryoZeta may use">
                {gpus.map((gpu) => {
                  const selected = allowed.includes(gpu.index)
                  return (
                    <button
                      key={gpu.index}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => toggleGpu(gpu.index)}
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
            )}
          </SettingsRow>

          <SettingsRow
            title="MSA server"
            description="The ColabFold server that builds the sequence alignments."
            details="The default is the public ColabFold MMseqs2 server; your lab may run its own. The protein sequences of each job go to this server."
            htmlFor="settings-cryozeta-msa"
            stacked
          >
            <Input
              id="settings-cryozeta-msa"
              mono
              value={server}
              onChange={(event) => setServer(event.target.value)}
              onBlur={commitServer}
              onKeyDown={(event) => {
                if (event.key === 'Enter') event.currentTarget.blur()
              }}
              spellCheck={false}
              autoComplete="off"
            />
          </SettingsRow>
        </>
      ) : null}
    </SettingsGroup>
  )
}
