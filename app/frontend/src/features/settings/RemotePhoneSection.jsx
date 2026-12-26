// Settings > iPhone: reach this computer from the CryoPilot iPhone app through
// the relay. The phone and this computer encrypt everything end to end; the
// relay only forwards it. Shows the connection, a QR code to pair a phone, and
// the paired phones, each of which can be revoked. The CryoPilot relay is the
// default; a lab's own relay and its access token sit in a collapsed section at the end.
import { useEffect, useRef, useState } from 'react'
import { ChevronRight, Copy, LoaderCircle, QrCode, RefreshCw, Smartphone, X } from 'lucide-react'
import { api } from '../../lib/api'
import { cx } from '../../lib/cx'
import { formatRelative } from '../../lib/format'
import { useApp } from '../../store/app'
import { Button, ConfirmDialog, Details, IconButton, Input, Spinner, StatusDot, Switch } from '../../components/ui'
import { SettingsGroup, SettingsRow } from './controls'
import {
  DEFAULT_RELAY_URL,
  accessTokenProblem,
  connectionLabel,
  formatCountdown,
  isCustomRelay,
  machineIdGroups,
  pairingImage,
  pollRemoteStatus,
  relayUrlProblem,
  relayHost,
  remainingFraction,
  secondsLeft,
} from './remotePhone'

function useRemoteStatus(busy) {
  const [status, setStatus] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (busy) return
    return pollRemoteStatus(api.remoteStatus, (next) => {
      setStatus(next)
      setError('')
    }, (err) => setError(err.message))
  }, [busy])
  return { status, setStatus, error }
}

export function RemotePhoneSection() {
  const toast = useApp((state) => state.toast)
  const [busy, setBusy] = useState(false)
  const { status, setStatus, error } = useRemoteStatus(busy)
  const restorePairFocus = useRef(false)
  const [pairing, setPairing] = useState(null)

  const save = async (body) => {
    setBusy(true)
    try {
      const next = await api.saveRemote(body)
      setStatus(next)
      // A new relay or access token restarts the connection and voids any code on screen.
      if (!next.enabled || next.relay_url !== status.relay_url || 'access_token' in body) setPairing(null)
      return true
    } catch (err) {
      toast({ title: 'Could not save the iPhone settings', description: err.message, tone: 'error' })
      return false
    } finally {
      setBusy(false)
    }
  }

  const pair = async () => {
    if (busy) return
    setBusy(true)
    const receivedAt = Date.now()
    try {
      const response = await api.pairRemote()
      const knownDevices = new Map(status.devices.map((device) => [device.device_id, device.created_at]))
      setPairing({ ...response, receivedAt, knownDevices })
    } catch (err) {
      toast({ title: 'Could not make a pairing code', description: err.message, tone: 'error' })
    } finally {
      setBusy(false)
    }
  }

  // A phone that appears while the code shows has just paired with it.
  const newDevice = pairing && status?.devices?.find((device) => pairing.knownDevices.get(device.device_id) !== device.created_at)
  useEffect(() => {
    if (pairing && (!status?.enabled || pairing.relay_url !== status.relay_url)) setPairing(null)
    if (!newDevice) return
    setPairing(null)
    toast({ title: `${newDevice.name || 'iPhone'} is paired`, tone: 'success' })
  }, [newDevice, toast, pairing, status?.enabled, status?.relay_url])

  if (!status) {
    return error ? <p role="alert" className="text-sm text-danger">{error}</p> : <Spinner />
  }
  const connection = connectionLabel(status)
  const customRelay = isCustomRelay(status.relay_url)
  return (
    <>
      {error ? <p role="alert" className="text-sm text-danger">Could not refresh iPhone access. {error}</p> : null}
      <SettingsGroup>
        <SettingsRow
          title="iPhone access"
          description="Follow and steer your sessions from your iPhone."
          details={
            <>
              <p>This computer keeps one outgoing connection to the relay, so no port needs to be open. Each phone sets up its own keys with this computer when it pairs, and the relay cannot read what it forwards.</p>
              <p>Phones cannot open terminals, change settings, update CryoPilot, or browse this computer&apos;s files.</p>
            </>
          }
          htmlFor="remote-enabled"
        >
          <Switch id="remote-enabled" label="iPhone access" checked={status.enabled} disabled={busy} onCheckedChange={(checked) => save({ enabled: checked })} />
        </SettingsRow>
        {status.enabled ? (
          <SettingsRow
            title="Connection"
            description={
              <span className="animate-fade-in">
                {connection.label}
                {customRelay ? <span className="text-faint"> · via {relayHost(status.relay_url)}</span> : null}
              </span>
            }
          >
            <span className="flex h-7 items-center">{connection.dot ? <StatusDot state={connection.dot} className="h-2 w-2" /> : null}</span>
          </SettingsRow>
        ) : null}
      </SettingsGroup>

      <SettingsGroup title="Pair an iPhone">
        {pairing ? (
          <PairingCode
            key={pairing.receivedAt}
            pairing={pairing}
            tokenRequired={status.access_token_set}
            busy={busy}
            onRegenerate={pair}
            onDone={() => {
              restorePairFocus.current = true
              setPairing(null)
            }}
          />
        ) : (
          <div className="flex animate-fade-in flex-wrap items-center gap-x-4 gap-y-3 rounded-xl border border-dashed border-line-strong/70 px-4 py-3.5">
            <span aria-hidden className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-subtle text-muted">
              <QrCode size={17} strokeWidth={1.75} />
            </span>
            <p className="min-w-[160px] flex-1 text-sm text-muted">
              {status.enabled ? 'Show a one-time code to scan with the CryoPilot app.' : 'Turn on iPhone access first.'}
            </p>
            <Button
              ref={(button) => {
                if (button && restorePairFocus.current) {
                  restorePairFocus.current = false
                  button.focus()
                }
              }}
              icon={Smartphone}
              variant="secondary"
              disabled={!status.enabled || busy}
              onClick={pair}
            >
              Pair new iPhone
            </Button>
          </div>
        )}
      </SettingsGroup>

      <SettingsGroup title="Paired iPhones">
        <DeviceList
          devices={status.devices}
          busy={busy}
          setBusy={setBusy}
          onRevoked={(id) => setStatus((current) => ({ ...current, devices: current.devices.filter((d) => d.device_id !== id) }))}
        />
      </SettingsGroup>

      <CustomRelay status={status} custom={customRelay} busy={busy} onSave={save} />
    </>
  )
}

/**
 * Collapsed by default: almost everyone uses the CryoPilot relay, which the QR code
 * already gives the phone. The summary names the relay when it is not the default.
 */
function CustomRelay({ status, custom, busy, onSave }) {
  return (
    <details className="group mt-8 border-t border-line pt-3">
      <summary className="-mx-1 flex w-fit cursor-pointer list-none items-center gap-1 rounded-md px-1 py-0.5 text-xs text-faint transition-colors hover:text-fg group-open:text-muted [&::-webkit-details-marker]:hidden">
        <ChevronRight aria-hidden size={13} strokeWidth={2} className="transition-transform duration-200 group-open:rotate-90" />
        Custom relay
        {custom ? <span className="text-muted">· {relayHost(status.relay_url)}</span> : null}
      </summary>
      <div className="animate-fade-in">
        <p className="mt-2 text-xs text-muted">Only for a lab that runs its own relay. Pairing codes made afterwards point phones to it.</p>
        <RelayUrlRow saved={status.relay_url} custom={custom} busy={busy} onSave={(relay_url) => onSave({ relay_url })} />
        <AccessTokenRow saved={status.access_token_set} busy={busy} onSave={(access_token) => onSave({ access_token })} />
      </div>
    </details>
  )
}

function RelayUrlRow({ saved, custom, busy, onSave }) {
  const [value, setValue] = useState(saved || DEFAULT_RELAY_URL)
  useEffect(() => setValue(saved || DEFAULT_RELAY_URL), [saved])
  const problem = relayUrlProblem(value)
  const commit = async () => {
    const next = value.trim() || DEFAULT_RELAY_URL
    if (next === saved || problem) return
    if (!(await onSave(next))) setValue(saved || DEFAULT_RELAY_URL)
  }
  return (
    <SettingsRow stacked title="Relay address" description="Clear it to use the CryoPilot relay again." htmlFor="remote-relay" error={problem}>
      <div className="flex items-center gap-2">
        <Input
          id="remote-relay"
          mono
          className="min-w-0 flex-1"
          aria-description={problem || undefined}
          value={value}
          invalid={Boolean(problem)}
          disabled={busy}
          spellCheck={false}
          autoComplete="off"
          placeholder={DEFAULT_RELAY_URL}
          onChange={(event) => setValue(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') event.currentTarget.blur()
            if (event.key === 'Escape') setValue(saved || DEFAULT_RELAY_URL)
          }}
        />
        {custom ? (
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => onSave(DEFAULT_RELAY_URL)}>
            Use default
          </Button>
        ) : null}
      </div>
    </SettingsRow>
  )
}

/** Write-only: the server reports only whether a token is saved, so the field starts empty. */
function AccessTokenRow({ saved, busy, onSave }) {
  const [value, setValue] = useState('')
  const problem = accessTokenProblem(value)
  // Saving any token restarts the relay connection, so skip empty or invalid input.
  const commit = async () => {
    const next = value.trim()
    if (!next || problem) return
    if (await onSave(next)) setValue('')
  }
  return (
    <SettingsRow
      stacked
      title="Access token"
      description={saved ? 'A token is saved. Enter a new one to replace it.' : 'Only if your relay asks for one. Each iPhone enters it when it pairs.'}
      htmlFor="remote-token"
      error={problem}
    >
      <div className="flex items-center gap-2">
        <Input
          id="remote-token"
          type="password"
          mono
          className="min-w-0 flex-1"
          aria-description={problem || undefined}
          value={value}
          invalid={Boolean(problem)}
          disabled={busy}
          spellCheck={false}
          autoComplete="off"
          data-1p-ignore
          placeholder={saved ? '••••••••' : 'None'}
          onChange={(event) => setValue(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') event.currentTarget.blur()
            if (event.key === 'Escape') setValue('')
          }}
        />
        {saved ? (
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => onSave('')}>
            Remove
          </Button>
        ) : null}
      </div>
    </SettingsRow>
  )
}

function PairingCode({ pairing, tokenRequired, busy, onRegenerate, onDone }) {
  const toast = useApp((state) => state.toast)
  const card = useRef(null)
  const [image, setImage] = useState(null)
  const [now, setNow] = useState(Date.now)
  const left = secondsLeft(pairing.expires_in, pairing.receivedAt, now)
  const expired = left === 0

  useEffect(() => {
    let current = true
    pairingImage(pairing.uri)
      .then((qr) => current && setImage(qr))
      .catch(() => current && setImage(''))
    return () => { current = false }
  }, [pairing.uri])

  // Bring the whole card into view in a short Settings window, without jumping when it already fits.
  useEffect(() => {
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    card.current?.scrollIntoView({ block: 'nearest', behavior: still ? 'auto' : 'smooth' })
  }, [])

  useEffect(() => {
    if (expired) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [expired])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(pairing.uri)
      toast({ title: 'Pairing link copied', description: 'Anyone with it can pair a phone until it is used or expires.', tone: 'success' })
    } catch {
      toast({ title: 'Could not copy the pairing link', description: 'Allow clipboard access or scan the QR code.', tone: 'error' })
    }
  }

  const regenerate = (
    <Button autoFocus size="sm" variant={expired ? 'primary' : 'ghost'} icon={RefreshCw} disabled={busy} onClick={onRegenerate}>
      New code
    </Button>
  )

  return (
    // Side by side when the card is wide enough, stacked on narrow screens.
    <div ref={card} className="@container relative scroll-my-4 animate-fade-in rounded-2xl border border-line bg-elevated p-5">
      <IconButton icon={X} label="Done" size="sm" side="left" disabled={busy} onClick={onDone} className="absolute right-3 top-3" />
      <div className="flex flex-col items-center gap-6 @[30rem]:flex-row">
        <QrTile image={image} expired={expired} onError={() => setImage('')} />

        <div className="flex w-full min-w-0 flex-1 flex-col gap-4">
          {expired ? (
            <div>
              <p role="status" className="pr-8 text-md font-semibold tracking-[-0.01em] text-fg">This code has expired</p>
              <p className="mt-1 text-sm text-muted">Make a new one to pair your iPhone.</p>
            </div>
          ) : (
            <>
              <div>
                <p className="flex items-center gap-1.5 pr-8 text-md font-semibold tracking-[-0.01em] text-fg">
                  Scan with your iPhone
                  <Details label="About pairing codes">
                    <p>A code works once and for 5 minutes. Anyone with the code or link can pair a phone until then, so share it only with yourself.</p>
                  </Details>
                </p>
                <p className="mt-1 text-sm text-muted text-pretty">Scan it in the CryoPilot app, and check that the machine ID matches before you pair.</p>
              </div>

              <div className="rounded-xl bg-subtle px-3 py-2.5">
                <p className="truncate text-2xs text-faint">Machine ID · {pairing.server_name || 'this computer'}</p>
                <p className="mt-0.5 whitespace-nowrap font-mono text-sm tracking-[0.08em] text-fg">{machineIdGroups(pairing.machine_id)}</p>
              </div>

              {tokenRequired ? (
                <p className="text-xs text-muted">Enter the private relay’s access token on your iPhone too. The QR code does not include it.</p>
              ) : null}

              <Countdown left={left} total={pairing.expires_in} />
            </>
          )}

          <div className="flex flex-wrap items-center gap-1.5">
            {!expired ? (
              <Button size="sm" variant="secondary" icon={Copy} disabled={busy} onClick={copy}>
                Copy link
              </Button>
            ) : null}
            {regenerate}
          </div>
        </div>
      </div>
    </div>
  )
}

/**
 * The QR code on a white tile in either theme, so its dark modules keep their
 * white quiet zone. The tile settles in and the code is uncovered like a scan.
 */
function QrTile({ image, expired, onError }) {
  if (expired || image === '') {
    return (
      <div className="flex aspect-square w-[240px] max-w-full shrink-0 animate-fade-in flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-line-strong bg-subtle p-6 text-center">
        <QrCode size={28} strokeWidth={1.5} className="text-faint" />
        {image === '' && !expired ? (
          <p role="alert" className="text-xs text-danger">Could not draw the QR code. Copy the link or make a new code.</p>
        ) : (
          <p className="text-xs text-faint">Expired</p>
        )}
      </div>
    )
  }
  return (
    <div className="flex aspect-square w-[240px] max-w-full shrink-0 animate-tile-in items-center justify-center rounded-2xl bg-white p-2 shadow-[0_1px_2px_rgb(0_0_0/0.06),0_12px_32px_-16px_rgb(0_0_0/0.35)] ring-1 ring-black/5">
      {image ? (
        <img src={image.src} width={image.size} height={image.size} alt="Pairing QR code" onError={onError} className="animate-qr-reveal" />
      ) : (
        <LoaderCircle size={16} aria-label="Drawing the QR code" className="animate-spin text-black/40" />
      )}
    </div>
  )
}

/** Time left on the code, as a draining bar and m:ss. The bar turns orange for the last 30 seconds. */
function Countdown({ left, total }) {
  const fraction = remainingFraction(left, total)
  return (
    <div className="flex items-center gap-3">
      <span aria-hidden className="relative h-1 flex-1 overflow-hidden rounded-full bg-line">
        <span
          className={cx(
            'absolute inset-0 origin-left rounded-full transition-[transform,background-color] duration-1000 ease-linear',
            left <= 30 ? 'bg-warning' : 'bg-accent',
          )}
          style={{ transform: `scaleX(${fraction})` }}
        />
      </span>
      <p role="timer" className="shrink-0 text-xs tabular-nums text-muted">
        Expires in {formatCountdown(left)}
      </p>
    </div>
  )
}

function DeviceList({ devices, onRevoked, busy, setBusy }) {
  const toast = useApp((state) => state.toast)
  const [revoking, setRevoking] = useState(null)

  const revoke = async () => {
    setBusy(true)
    try {
      await api.revokeRemoteDevice(revoking.device_id)
      onRevoked(revoking.device_id)
      setRevoking(null)
    } catch (err) {
      toast({ title: 'Could not revoke the iPhone', description: err.message, tone: 'error' })
    } finally {
      setBusy(false)
    }
  }

  if (!devices.length) return <p className="text-sm text-muted">No paired iPhones yet.</p>
  return (
    <>
      <ul className="overflow-hidden rounded-xl border border-line">
        {devices.map((device, index) => (
          <li key={device.device_id} className={index ? 'flex items-center gap-3 border-t border-line px-3.5 py-3' : 'flex items-center gap-3 px-3.5 py-3'}>
            <Smartphone size={16} strokeWidth={1.75} className="shrink-0 text-muted" />
            <div className="min-w-0 flex-1">
              <p className="flex items-center gap-2 truncate text-sm font-medium text-fg">
                {device.name || 'iPhone'}
                {device.connected ? (
                  <span className="inline-flex items-center gap-1 text-xs font-normal text-muted">
                    <StatusDot state="completed" />
                    Online
                  </span>
                ) : null}
              </p>
              <p className="truncate text-xs text-muted">
                Paired {formatRelative(device.created_at)}
                {device.last_seen_at ? ` · last seen ${formatRelative(device.last_seen_at)}` : ''}
              </p>
            </div>
            <Button size="sm" variant="danger-ghost" disabled={busy} aria-label={`Revoke ${device.name || 'iPhone'}`} onClick={() => setRevoking(device)}>
              Revoke
            </Button>
          </li>
        ))}
      </ul>
      <ConfirmDialog
        open={Boolean(revoking)}
        onOpenChange={(open) => !open && setRevoking(null)}
        title={`Revoke ${revoking?.name || 'this iPhone'}?`}
        description="The phone is disconnected now and can no longer reach this computer. To use it again, pair it with a new code."
        confirmLabel="Revoke"
        onConfirm={revoke}
        busy={busy}
      />
    </>
  )
}
