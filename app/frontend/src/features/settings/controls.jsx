// Settings controls: a settings row, the model field with suggestions, the
// reasoning-effort picker, a hook that saves a change and updates setup, and
// a hook for a text field that saves when the user leaves it.
import { Fragment, useCallback, useEffect, useRef, useState } from 'react'
import { ChevronDown } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { useApp } from '../../store/app'
import { Details, Input, Menu, MenuContent, MenuItem, MenuLabel, MenuSeparator, MenuTrigger, Segmented } from '../../components/ui'
import { EFFORTS } from '../new/AgentChips'
import { supportsEffort } from '../setup/services'
import { modelLabel } from './localModels'
import { groupModels, pickerModels } from './myModels'

/** Saves a settings change and puts the new setup in the store. Throws after toasting on failure. */
export function useSaveSettings() {
  const setSetup = useApp((state) => state.setSetup)
  const toast = useApp((state) => state.toast)
  return useCallback(
    async (body, { errorTitle = 'Could not save the setting' } = {}) => {
      try {
        const next = await api.saveSettings(body)
        setSetup(next)
        return next
      } catch (err) {
        toast({ title: errorTitle, description: err.message, tone: 'error' })
        throw err
      }
    },
    [setSetup, toast],
  )
}

/**
 * A text setting saved when the field loses focus or Enter is pressed. Spread the
 * result on an <Input>, or on a <PathInput>, whose onChange gives the text itself.
 */
export function useCommittedText(saved, fallback, onCommit) {
  const [value, setValue] = useState(saved || fallback)
  useEffect(() => setValue(saved || fallback), [saved, fallback])
  const commit = () => {
    const next = value.trim()
    if (next === (saved || fallback)) return
    onCommit(next, () => setValue(saved || fallback))
  }
  const props = {
    value,
    onChange: (next) => setValue(typeof next === 'string' ? next : next.target.value),
    onBlur: commit,
    onKeyDown: (event) => {
      if (event.key === 'Enter') event.currentTarget.blur()
    },
    spellCheck: false,
    autoComplete: 'off',
  }
  return props
}

/** A heading for a group of rows inside a settings section. `details` shows on hover beside the title. */
export function SettingsGroup({ title, description, details, children, className }) {
  return (
    <section className={cx('mt-8 first:mt-0', className)}>
      {title ? (
        <h3 className="flex items-center gap-1.5 text-sm font-semibold text-fg">
          {title}
          <Details label={`More about ${title}`}>{details}</Details>
        </h3>
      ) : null}
      {description ? <p className="mt-0.5 text-sm text-muted">{description}</p> : null}
      <div className={title || description ? 'mt-3' : ''}>{children}</div>
    </section>
  )
}

/** Label and description on the left, the control on the right (or below with `stacked`). `details` shows on hover beside the label. */
export function SettingsRow({ title, description, details, htmlFor, error, stacked = false, children }) {
  return (
    <div
      className={cx(
        'border-b border-line py-3.5 last:border-b-0',
        stacked ? 'flex flex-col gap-3' : 'flex flex-wrap items-start justify-between gap-x-6 gap-y-3',
      )}
    >
      <div className="min-w-[200px] flex-1">
        <div className="flex items-center gap-1.5">
          <label htmlFor={htmlFor} className="block text-sm font-medium text-fg">
            {title}
          </label>
          <Details label={`More about ${title}`}>{details}</Details>
        </div>
        {description ? <p className="mt-0.5 text-sm text-muted">{description}</p> : null}
        {error ? <p className="mt-1 text-xs text-danger">{error}</p> : null}
      </div>
      <div className={cx(stacked ? 'min-w-0' : 'shrink-0 pt-px')}>{children}</div>
    </div>
  )
}

/**
 * Free-text model name with a menu of My models. Commits on Enter, on
 * blur, and when a model is picked; an empty field restores the value.
 * `onCommit(model)` may return false (or a promise of false) when saving failed.
 */
export function ModelInput({ id, value, onCommit, invalid, className }) {
  const [text, setText] = useState(value || '')
  const myModels = useApp((state) => state.setup?.my_models)
  const setSettingsSection = useApp((state) => state.setSettingsSection)
  const lastSent = useRef(value || '')

  useEffect(() => {
    setText(value || '')
    lastSent.current = value || ''
  }, [value])

  const commit = (next = text) => {
    const model = next.trim()
    if (!model) {
      setText(value || '')
      return
    }
    if (model === lastSent.current) return
    lastSent.current = model
    Promise.resolve(onCommit(model)).then((saved) => {
      // A rejected name can be sent again after the user looks at the error.
      if (saved === false) lastSent.current = value || ''
    })
  }

  const groups = groupModels(pickerModels(myModels, value))
  const pick = (model) => {
    setText(model)
    commit(model)
  }

  return (
    <div className={cx('relative', className)}>
      <Input
        id={id}
        value={text}
        mono
        invalid={invalid}
        spellCheck={false}
        autoComplete="off"
        placeholder="gpt-5.5"
        onChange={(event) => setText(event.target.value)}
        onBlur={() => commit()}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            event.preventDefault()
            commit()
          }
          if (event.key === 'Escape') setText(value || '')
        }}
        className="pr-9"
      />
      <Menu>
        <MenuTrigger asChild>
          <button
            type="button"
            aria-label="My models"
            className="absolute right-1 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-md text-faint hover:bg-hover hover:text-fg data-[state=open]:bg-hover"
          >
            <ChevronDown size={14} strokeWidth={1.75} />
          </button>
        </MenuTrigger>
        <MenuContent align="end" className="max-h-[var(--radix-dropdown-menu-content-available-height)] w-[240px] overflow-y-auto">
          {groups.map((group, index) => (
            <Fragment key={group.service}>
              {index ? <MenuSeparator /> : null}
              <MenuLabel>{group.label}</MenuLabel>
              {group.models.map((model) => (
                <MenuItem key={model} checked={model === value} onSelect={() => pick(model)}>
                  <span title={model} className={cx('truncate', group.service !== 'ollama' && 'font-mono text-[12.5px]')}>{modelLabel(model)}</span>
                </MenuItem>
              ))}
            </Fragment>
          ))}
          <MenuSeparator />
          <MenuItem onSelect={() => setSettingsSection('models')}>{myModels?.length ? 'Edit My models' : 'Add models to My models'}</MenuItem>
        </MenuContent>
      </Menu>
    </div>
  )
}

/**
 * Reasoning effort as a segmented control; `options` defaults to the efforts
 * both agents accept. Levels that `model` does not accept are disabled.
 */
export function EffortPicker({ value, onChange, options = EFFORTS, model, ariaLabel = 'Reasoning effort' }) {
  if (model?.startsWith('ollama/')) return <span className="text-sm text-muted">Set thinking in Local models.</span>
  const choices = options.map((option) => ({ ...option, disabled: !supportsEffort(model, option.value) }))
  return <Segmented value={value} onChange={onChange} options={choices} size="sm" ariaLabel={ariaLabel} />
}
