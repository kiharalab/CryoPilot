// Settings > Reconstruction > RELION: lets the reconstruction agent run RELION
// jobs beside CryoSPARC. RELION runs on this computer, where CryoSPARC is: the
// setup command puts its programs on PATH, and Check finds them the way a job does.
import { useCallback, useEffect, useRef, useState } from 'react'
import { CircleCheck, CircleX, Info, RefreshCw } from 'lucide-react'
import { api } from '../../lib/api'
import { useApp } from '../../store/app'
import { Button, Input, Switch } from '../../components/ui'
import { PathInput } from '../new/PathInput'
import { GpuPicker } from './GpuPicker'
import { SettingsGroup, SettingsRow, useCommittedText, useSaveSettings } from './controls'

// The check reports free and total memory; the picker takes total and used.
const pickerGpu = (gpu) => ({
  index: gpu.index,
  name: gpu.name,
  memory_mb: gpu.memory_total_mb,
  used_mb: gpu.memory_total_mb - gpu.memory_free_mb,
})

function CheckResult({ result, error, command }) {
  if (error) return <p className="text-sm text-danger">{error}</p>
  if (!result) return null
  // Without a setup command, a computer that has no RELION is not a fault: sessions run without it.
  if (!result.ok && !command && result.missing?.length) {
    return (
      <p className="flex items-start gap-1.5 text-sm text-muted">
        <Info size={15} strokeWidth={1.75} className="mt-0.5 shrink-0" />
        <span className="min-w-0">RELION was not found on this computer. Sessions run without it.</span>
      </p>
    )
  }
  const Icon = result.ok ? CircleCheck : CircleX
  return (
    <div className="space-y-1.5">
      <p className="flex items-start gap-1.5 text-sm text-fg">
        <Icon size={15} strokeWidth={1.75} className={result.ok ? 'mt-0.5 shrink-0 text-success' : 'mt-0.5 shrink-0 text-danger'} />
        <span className="min-w-0 break-words">{result.ok ? `RELION ${result.version} is ready.` : result.error}</span>
      </p>
      {result.ok ? (
        <p className="text-sm text-muted">
          {result.blush ? 'Blush is available.' : 'Blush was not found (relion_python_blush).'}{' '}
          {result.mpi ? 'MPI is available.' : 'MPI was not found (mpirun and relion_refine_mpi).'}
        </p>
      ) : null}
    </div>
  )
}

export function RelionSettings() {
  const relion = useApp((state) => state.setup?.relion) || {}
  const save = useSaveSettings()
  const [result, setResult] = useState(null)
  // The GPUs of this computer do not depend on the setup command, so they stay when the command changes.
  const [gpus, setGpus] = useState(null)
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState(null)
  const checkedOnOpen = useRef(false)

  const setup = useCommittedText(relion.setup, '', (value, undo) => save({ relion: { setup: value } }).catch(undo))
  const workdir = useCommittedText(relion.workdir, '', (value, undo) => save({ relion: { workdir: value } }).catch(undo))

  // A result belongs to the command it was checked with.
  const command = setup.value.trim()
  useEffect(() => {
    setResult(null)
    setCheckError(null)
  }, [command])

  // Checks the command in the field, saved or not. It runs a login shell, which can take some seconds.
  const check = useCallback(async () => {
    setChecking(true)
    setCheckError(null)
    try {
      const checked = await api.checkRelion(command)
      setResult(checked)
      setGpus((checked.gpus || []).map(pickerGpu))
    } catch (err) {
      setResult(null)
      setCheckError(err.message)
    } finally {
      setChecking(false)
    }
  }, [command])

  // With RELION in use, check once when the section opens, so the GPUs are there to choose from.
  useEffect(() => {
    if (!relion.enabled || checkedOnOpen.current) return
    checkedOnOpen.current = true
    check()
  }, [relion.enabled, check])

  return (
    <SettingsGroup
      title="RELION"
      description="The reconstruction agent can run RELION jobs beside CryoSPARC: Blush refinement, 3D classification without alignment, multi-body refinement, CTF refinement, and Bayesian polishing. Results come back to the CryoSPARC project as jobs."
      details="RELION must be installed on this computer, where CryoSPARC runs. On a computer without RELION, sessions run without it."
    >
      <SettingsRow
        title="Use RELION"
        description="On by default. A change applies to sessions you start after it."
        details="A session uses RELION when this is on and RELION is found at its start. It keeps that setting when you resume it, and its run report says so."
        htmlFor="settings-relion"
      >
        <Switch
          id="settings-relion"
          label="Use RELION"
          checked={Boolean(relion.enabled)}
          onCheckedChange={(checked) => save({ relion: { enabled: checked } }).catch(() => {})}
        />
      </SettingsRow>

      <SettingsRow
        title="Setup command"
        description="Optional. Runs before each RELION program."
        details="For a computer that needs RELION loaded first, for example module load relion/5.1.1. It runs in a login shell, as in your terminal. Leave it empty when the RELION programs are already on PATH."
        htmlFor="settings-relion-setup"
        stacked
      >
        <div className="flex gap-2">
          <Input id="settings-relion-setup" mono className="min-w-0 flex-1" placeholder="module load relion/5.1.1" {...setup} />
          <Button icon={RefreshCw} loading={checking} onClick={check}>
            Check
          </Button>
        </div>
        <CheckResult result={result} error={checkError} command={command} />
      </SettingsRow>

      <SettingsRow
        title="Work folder"
        description="Optional. Empty uses a relion folder inside each CryoSPARC project."
        details="Each RELION job has its own folder here, with the script that ran and its output."
        htmlFor="settings-relion-workdir"
        stacked
      >
        <PathInput id="settings-relion-workdir" dirsOnly placeholder="/data/relion" {...workdir} />
      </SettingsRow>

      <SettingsRow
        title="GPUs RELION may use"
        description="With none chosen, any GPU can be used."
        details="A RELION job takes its GPUs from these when they have enough free memory, and RELION jobs of one project do not share a GPU."
        stacked
      >
        <GpuPicker
          label="GPUs RELION may use"
          gpus={gpus}
          allowed={relion.gpus || []}
          onChange={(next) => save({ relion: { gpus: next } }).catch(() => {})}
          checking={checking}
          where="on this computer"
        />
      </SettingsRow>
    </SettingsGroup>
  )
}
