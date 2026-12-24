import { useEffect, useState } from 'react'
import { Activity } from 'lucide-react'
import { Popover, PopoverContent, PopoverTrigger } from '../../components/ui'
import { modelLabel } from '../settings/localModels'
import { api } from '../../lib/api'
import { formatTokens, gib } from '../../lib/format'

function useMetrics(id, active) {
  const [metrics, setMetrics] = useState({})
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let timer
    let pending = false
    async function refresh() {
      if (document.hidden || pending) return
      pending = true
      const sample = await api.ollamaMetrics(id, signal).catch(() => ({}))
      pending = false
      if (signal.aborted) return
      setMetrics(sample)
      timer = setTimeout(refresh, active ? 750 : 8000)
    }
    function visibilityChanged() {
      clearTimeout(timer)
      if (!document.hidden) refresh()
    }
    refresh()
    document.addEventListener('visibilitychange', visibilityChanged)
    return () => {
      controller.abort()
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', visibilityChanged)
    }
  }, [id, active])
  return metrics
}

export function LocalModelStats({ session, model, active }) {
  const { generating, tokens_per_second: rate, loaded, size, size_vram: gpu, rss, measured, context_length: context } = useMetrics(session.id, active)
  const name = modelLabel(model) || 'Ollama'
  const speed = rate > 0 ? `${rate.toFixed(1)} tok/s` : '— tok/s'
  const memory = loaded ? `${measured ? '' : '≈'}${gib(gpu || size)}` : loaded === false ? 'Unloaded' : '— GiB'
  const ram = measured ? rss : Math.max(0, size - (gpu || 0))
  const usage = session.usage
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label="Local model performance"
          className="mr-1 inline-flex max-w-[calc(100cqw-6.5rem)] items-center gap-1.5 whitespace-nowrap rounded-md px-1.5 py-0.5 text-xs tabular-nums text-faint transition-colors hover:bg-hover hover:text-fg"
        >
          <Activity size={13} strokeWidth={1.75} className={`hidden shrink-0 @[340px]:block ${generating ? 'text-success' : ''}`} />
          <span className={generating ? 'text-fg' : ''}>{!generating && rate > 0 && 'Last '}{speed}</span>
          <span aria-hidden>·</span>
          <span>{memory}{loaded && <span className="hidden @[340px]:inline">{gpu ? ' VRAM' : ' RAM'}</span>}</span>
          <span className="ml-1 hidden max-w-40 truncate @[390px]:block">{name}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" side="top" className="w-72 p-4">
        <p className="break-words text-sm font-medium text-fg">{name}</p>
        <p className="mt-0.5 break-all text-xs text-muted">{model}</p>
        <dl className="mt-3 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 text-xs tabular-nums text-muted [&_dd]:text-right [&_dd]:text-fg">
          <dt>{generating ? 'Generating' : 'Last response'}</dt><dd>{speed}</dd>
          {!loaded && <><dt>Model memory</dt><dd>{loaded === false ? 'Unloaded' : 'Unavailable'}</dd></>}
          {loaded && <>
            {gpu != null && <><dt>GPU memory</dt><dd>{gib(gpu)}</dd></>}
            {ram != null && <><dt>{measured ? 'Resident RAM' : 'System memory'}</dt><dd>{gib(ram)}</dd></>}
          </>}
          {context > 0 && <><dt>Context window</dt><dd>{context.toLocaleString()}</dd></>}
          <dt>Session input</dt><dd>{formatTokens(usage?.input_tokens)} tokens</dd>
          <dt>Session output</dt><dd>{formatTokens(usage?.output_tokens)} tokens</dd>
        </dl>
        {loaded && <p className="mt-2 text-xs text-faint">{measured ? 'Memory used by the model process.' : 'Memory estimated by Ollama.'}</p>}
      </PopoverContent>
    </Popover>
  )
}
