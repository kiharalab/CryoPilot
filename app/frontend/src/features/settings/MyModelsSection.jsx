// Settings > My models: the models the model menus offer. The user's list,
// each model removable, then a searchable list of every model CryoPilot
// supports, from which several can be selected and added at once. Each
// provider shows whether its API key is set.
import { useState } from 'react'
import { Check, Search, X } from 'lucide-react'
import { cx } from '../../lib/cx'
import { pluralize } from '../../lib/format'
import { useApp } from '../../store/app'
import { Button, IconButton, Input } from '../../components/ui'
import { localMatches, modelLabel } from './localModels'
import { PROVIDERS, addModels, groupModels, providerInfo, searchCatalogue } from './myModels'
import { SettingsGroup, useSaveSettings } from './controls'

/** Whether the provider's API key is set, with a way to add it when it is not. */
function KeyStatus({ service }) {
  const configured = useApp((state) => Boolean(state.setup?.[service]?.configured))
  const setSettingsSection = useApp((state) => state.setSettingsSection)
  if (service === 'ollama') {
    return <button type="button" className="text-xs text-accent-text hover:underline" onClick={() => setSettingsSection('ollama')}>Manage local models</button>
  }
  const name = providerInfo(service).keyName
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs text-muted">
      <span aria-hidden className={cx('h-1.5 w-1.5 rounded-full', configured ? 'bg-success' : 'bg-line-strong')} />
      {configured ? `${name} key set` : `Needs a ${name} key`}
      {configured ? null : (
        <button type="button" onClick={() => setSettingsSection('accounts')} className="rounded font-medium text-accent-text hover:underline">
          Add key
        </button>
      )}
    </span>
  )
}

function GroupHeader({ service, label, className }) {
  return (
    <div className={cx('flex h-9 items-center justify-between gap-3 bg-subtle px-3.5', className)}>
      <span className="text-xs font-medium text-muted">{label}</span>
      <KeyStatus service={service} />
    </div>
  )
}

/** The user's list, grouped by provider, each with a remove button. */
function MyModelsList({ models, onRemove, busy }) {
  if (!models.length) {
    return (
      <div className="rounded-xl border border-dashed border-line-strong px-4 py-6 text-center text-sm text-muted">
        No models yet. The model menus are empty until you add models from the list below.
      </div>
    )
  }
  return (
    <div className="overflow-hidden rounded-xl border border-line" aria-label="My models" role="list">
      {groupModels(models).map((group, index) => (
        <div key={group.service} role="presentation">
          <GroupHeader service={group.service} label={group.label} className={index > 0 && 'border-t border-line'} />
          {group.models.map((model) => (
            <div key={model} role="listitem" className="flex h-10 items-center justify-between gap-3 border-t border-line pl-3.5 pr-1.5">
              <span title={model} className={cx('min-w-0 truncate text-sm text-fg', group.service !== 'ollama' && 'font-mono text-[12.5px]')}>{modelLabel(model)}</span>
              <IconButton icon={X} label={`Remove ${model}`} size="sm" iconSize={14} disabled={busy} onClick={() => onRemove(model)} />
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}

function CheckBox({ checked, disabled }) {
  return (
    <span
      aria-hidden
      className={cx(
        'flex h-4 w-4 shrink-0 items-center justify-center rounded border transition-colors',
        checked ? 'border-accent bg-accent text-accent-fg' : 'border-line-strong bg-canvas',
        disabled && 'opacity-40',
      )}
    >
      {checked ? <Check size={12} strokeWidth={2.5} /> : null}
    </span>
  )
}

/** Every supported model, searchable; models not yet in My models can be selected. */
function Catalogue({ catalogue, mine, selected, onToggle }) {
  const [query, setQuery] = useState('')
  const setSection = useApp((state) => state.setSettingsSection)
  const local = query.trim() ? localMatches(query) : []
  const results = searchCatalogue(catalogue, query)
  const groups = PROVIDERS.map((provider) => ({ ...provider, entries: results.filter((entry) => entry.provider === provider.service) })).filter(
    (group) => group.entries.length,
  )
  return (
    <>
      <div className="relative">
        <Search size={14} strokeWidth={1.75} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-faint" />
        <Input
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search by model or provider"
          aria-label="Search models"
          spellCheck={false}
          autoComplete="off"
          className="pl-8"
        />
      </div>
      <div className="mt-2 max-h-[300px] overflow-y-auto rounded-xl border border-line" role="group" aria-label="Supported models">
        {local.length > 0 && (
          <button type="button" className="block w-full px-3.5 py-3 text-left text-sm hover:bg-hover" onClick={() => setSection('ollama')}>
            <span className="font-medium text-accent-text">Browse local models</span>
            <span className="mt-1 block text-xs text-muted">{local.map(({ name }) => name).join(' · ')}</span>
          </button>
        )}
        {groups.length ? (
          groups.map((group, index) => (
            <div key={group.service}>
              <GroupHeader service={group.service} label={group.label} className={cx('sticky top-0 z-10', index > 0 && 'border-t border-line')} />
              {group.entries.map((entry) => {
                const added = mine.includes(entry.id)
                const checked = selected.includes(entry.id)
                return (
                  <button
                    key={entry.id}
                    type="button"
                    role="checkbox"
                    aria-checked={added || checked}
                    disabled={added}
                    onClick={() => onToggle(entry.id)}
                    className="flex h-10 w-full items-center gap-3 border-t border-line px-3.5 text-left transition-colors hover:bg-hover focus-visible:bg-hover focus-visible:outline-none disabled:cursor-default disabled:hover:bg-transparent"
                  >
                    <CheckBox checked={added || checked} disabled={added} />
                    <span className={cx('min-w-0 flex-1 truncate font-mono text-[12.5px]', added ? 'text-muted' : 'text-fg')}>{entry.id}</span>
                    {added ? <span className="shrink-0 text-xs text-faint">In My models</span> : null}
                  </button>
                )
              })}
            </div>
          ))
        ) : !local.length && (
          <p className="px-4 py-6 text-center text-sm text-muted">No models match “{query.trim()}”.</p>
        )}
      </div>
    </>
  )
}

export function MyModelsSection() {
  const catalogue = useApp((state) => state.setup?.model_catalogue) || []
  const mine = useApp((state) => state.setup?.my_models) || []
  const save = useSaveSettings()
  const [selected, setSelected] = useState([])
  const [busy, setBusy] = useState(false)

  const saveList = async (next) => {
    setBusy(true)
    try {
      await save({ my_models: next }, { errorTitle: 'Could not save My models' })
      return true
    } catch {
      return false // toasted by useSaveSettings
    } finally {
      setBusy(false)
    }
  }

  const toggle = (id) => setSelected((current) => (current.includes(id) ? current.filter((entry) => entry !== id) : [...current, id]))
  const add = async () => {
    if (await saveList(addModels(mine, selected, catalogue))) setSelected([])
  }

  return (
    <>
      <p className="-mt-2 mb-6 text-sm text-muted">
        The model menus show only these models when you start a session. A session keeps the model it started with.
      </p>
      <SettingsGroup>
        <MyModelsList models={mine} busy={busy} onRemove={(model) => saveList(mine.filter((entry) => entry !== model))} />
      </SettingsGroup>
      <SettingsGroup title="Add models" description="Search by name or provider. Download local models in Discover.">
        <Catalogue catalogue={catalogue} mine={mine} selected={selected} onToggle={toggle} />
        <div className="mt-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-1 text-sm text-muted">
            {selected.length ? (
              <>
                <span>{pluralize(selected.length, 'model')} selected</span>
                <Button variant="ghost" size="sm" onClick={() => setSelected([])}>
                  Clear
                </Button>
              </>
            ) : (
              <span>Select models to add.</span>
            )}
          </div>
          <Button variant="primary" disabled={!selected.length} loading={busy && selected.length > 0} onClick={add}>
            Add to my models
          </Button>
        </div>
      </SettingsGroup>
    </>
  )
}
