// Shown above the message box: the question the agent asked, and the messages
// waiting for it. Queued messages can be cancelled, sent to the running turn
// (steer), or released after the queue was held.
import { useState } from 'react'
import { CircleHelp, CornerDownRight, ListOrdered, Play, X } from 'lucide-react'
import { api } from '../../lib/api'
import { useApp } from '../../store/app'
import { Button, IconButton } from '../../components/ui'
import { isWaiting, queueStateLabel } from './conversation'

/** The agent's open question with one button per option. Typing in the box answers it too. */
export function QuestionCard({ question, onAnswer, disabled }) {
  return (
    <div className="mb-2 max-h-[30dvh] overflow-y-auto rounded-xl border border-line bg-elevated px-3.5 py-3 shadow-popover" role="group" aria-label="The agent asks">
      <div className="flex items-start gap-2.5">
        <CircleHelp size={15} strokeWidth={1.75} className="mt-0.5 shrink-0 text-accent" />
        <p className="min-w-0 flex-1 whitespace-pre-wrap break-words text-sm text-fg">{question.prompt}</p>
      </div>
      {question.options.length ? (
        <div className="mt-2.5 flex flex-wrap gap-1.5 pl-6">
          {question.options.map((option) => (
            <Button key={option} size="sm" variant="secondary" className="h-auto! min-h-7 max-w-full py-1" disabled={disabled} onClick={() => onAnswer(option)}>
              <span className="min-w-0 text-left whitespace-normal [overflow-wrap:anywhere]">{option}</span>
            </Button>
          ))}
        </div>
      ) : null}
      <p className="mt-2 pl-6 text-xs text-faint">{question.options.length ? 'Pick an option or type your own answer below.' : 'Type your answer below.'}</p>
    </div>
  )
}

/**
 * The waiting messages. `active`: a turn is running, so a queued message can be
 * sent to it now. onChange requests a fresh inbox after an action.
 */
export function QueueList({ sessionId, inbox, active, onChange }) {
  const toast = useApp((state) => state.toast)
  const [busy, setBusy] = useState(null)
  const { queue, held, question } = inbox
  if (!queue.length) return null

  const run = async (key, action, failure) => {
    setBusy(key)
    try {
      await action()
    } catch (err) {
      toast({ title: failure, description: err.message, tone: 'error' })
    } finally {
      onChange()
      setBusy(null)
    }
  }

  return (
    <div className="mb-2 rounded-xl border border-line bg-elevated shadow-popover">
      <div className="flex items-center gap-2 px-3.5 pb-1 pt-2.5">
        <ListOrdered size={14} strokeWidth={1.75} className="shrink-0 text-muted" />
        <p className="min-w-0 flex-1 text-xs font-medium text-muted">
          {queue.length === 1 ? '1 message waiting' : `${queue.length} messages waiting`}
          {held ? ' · on hold until you resume' : question ? ' · waiting for your answer' : ''}
        </p>
        {held && !question ? (
          <Button
            size="xs"
            variant="secondary"
            icon={Play}
            loading={busy === 'resume'}
            onClick={() => run('resume', () => api.resumeQueue(sessionId), 'Could not resume the queue')}
          >
            Resume
          </Button>
        ) : null}
      </div>
      <ul className="max-h-48 overflow-y-auto px-1.5 pb-1.5">
        {queue.map((item) => {
          const waiting = isWaiting(item)
          return (
            <li key={item.id} className="group/queued flex items-start gap-2 rounded-lg px-2 py-1.5 hover:bg-hover">
              <p className="line-clamp-2 min-w-0 flex-1 whitespace-pre-wrap break-words text-sm text-fg">{item.content}</p>
              <span className="mt-0.5 shrink-0 text-xs text-faint">{queueStateLabel(item)}</span>
              {waiting && active && item.mode !== 'steer' ? (
                <IconButton
                  icon={CornerDownRight}
                  label="Send to the running turn"
                  size="xs"
                  disabled={busy !== null}
                  onClick={() => run(`steer:${item.id}`, () => api.steerQueued(sessionId, item.id), 'Could not send the message now')}
                />
              ) : null}
              {waiting ? (
                <IconButton
                  icon={X}
                  label="Cancel this message"
                  size="xs"
                  disabled={busy !== null}
                  onClick={() => run(`cancel:${item.id}`, () => api.cancelQueued(sessionId, item.id), 'Could not cancel the message')}
                />
              ) : null}
            </li>
          )
        })}
      </ul>
    </div>
  )
}
