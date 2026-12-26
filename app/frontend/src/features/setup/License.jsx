// The license agreement: the first step of setup, and a page of its own when
// an install set up under an earlier license opens this version. Agreeing is
// saved on the server, so on a shared server one person agrees for everyone.
import { useEffect, useState } from 'react'
import { api } from '../../lib/api'
import { useApp } from '../../store/app'
import { InlineError, Skeleton } from '../../components/ui'
import { Markdown } from '../../components/Markdown'
import { BrandMark } from '../../layout/Brand'
import { Code, SetupPage, StepFooter, StepLayout, order } from './SetupPage'

const LICENSE_URL = 'https://polyformproject.org/licenses/noncommercial/1.0.0'

function Contact() {
  return (
    <>
      Daisuke Kihara (
      <a href="mailto:dkihara@purdue.edu" className="text-accent-text hover:underline">
        dkihara@purdue.edu
      </a>
      )
    </>
  )
}

export function LicenseStep({ onBack, onDone, changed = false }) {
  const license = useApp((state) => state.setup?.license)
  const setSetup = useApp((state) => state.setSetup)
  const [text, setText] = useState(null)
  const [loadError, setLoadError] = useState('')
  const [declined, setDeclined] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    api
      .license()
      .then((result) => !cancelled && setText(result.text))
      .catch((err) => !cancelled && setLoadError(err.message))
    return () => {
      cancelled = true
    }
  }, [])

  const agree = async () => {
    if (license?.accepted) {
      onDone()
      return
    }
    setBusy(true)
    setError('')
    try {
      setSetup(await api.acceptLicense())
      await onDone()
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
  }

  if (declined) {
    return (
      <StepLayout
        title="License not accepted"
        description="CryoPilot can only be used under its license."
        footer={<StepFooter onPrimary={() => setDeclined(false)} primaryLabel="Read the license again" />}
      >
        <div className="space-y-2.5 text-sm text-muted">
          <p>
            For commercial use, contact <Contact />.
          </p>
          <p>
            To stop CryoPilot, press Ctrl-C in its terminal or run <Code>cryopilot stop</Code>.
          </p>
        </div>
      </StepLayout>
    )
  }

  return (
    <StepLayout
      title="License"
      description={
        changed
          ? 'CryoPilot now uses the PolyForm Noncommercial License 1.0.0. Agree to keep using it.'
          : 'Free for noncommercial use under the PolyForm Noncommercial License 1.0.0.'
      }
      details={
        <>
          <p>Academic research, teaching, and personal study are noncommercial.</p>
          <p>Universities, research institutes, and government labs may use CryoPilot whatever their funding.</p>
        </>
      }
      footer={
        <StepFooter
          onBack={onBack}
          onSkip={license?.accepted ? undefined : () => setDeclined(true)}
          skipLabel="Disagree"
          onPrimary={agree}
          primaryLabel={license?.accepted ? 'Continue' : 'Agree'}
          busy={busy || (text === null && !loadError)}
        />
      }
    >
      <div
        tabIndex={0}
        aria-label="License terms"
        className="h-[min(400px,48vh)] overflow-y-auto rounded-xl border border-line bg-inset px-5 py-4 transition-colors focus-visible:border-line-strong"
      >
        {loadError ? (
          <InlineError>
            Could not load the license: {loadError}. The terms are at{' '}
            <a href={LICENSE_URL} target="_blank" rel="noreferrer noopener" className="underline">
              polyformproject.org
            </a>
            .
          </InlineError>
        ) : text === null ? (
          <div className="flex flex-col gap-3">
            <Skeleton className="h-5 w-2/3" />
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-11/12" />
            <Skeleton className="h-4 w-4/5" />
          </div>
        ) : (
          <Markdown size="sm">{text}</Markdown>
        )}
      </div>

      <p className="mt-3 text-xs text-faint">
        {license?.accepted
          ? `You agreed${license.accepted_at ? ` on ${new Date(license.accepted_at).toLocaleDateString()}` : ''}. `
          : null}
        For commercial use, contact <Contact />.
      </p>
      {error ? <InlineError className="mt-4">{error}</InlineError> : null}
    </StepLayout>
  )
}

/** For installs set up under an earlier license: the agreement alone, before the workspace. */
export function LicenseGate({ onDone }) {
  return (
    <SetupPage width="max-w-[600px]">
      <div className="enter flex items-center gap-2.5" style={order(0)}>
        <BrandMark size={26} />
        <span className="text-base font-semibold tracking-[-0.01em]">CryoPilot</span>
      </div>
      <div className="flex flex-1 flex-col" style={{ '--enter-offset': 1 }}>
        <LicenseStep onDone={onDone} changed />
      </div>
    </SetupPage>
  )
}
