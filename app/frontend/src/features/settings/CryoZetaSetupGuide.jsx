// The setup guide for running CryoZeta yourself: on this computer, or on another
// computer over SSH (with the SSH key that needs). Opened from Settings > Modeling.
// The install steps follow CryoZeta's own README (github.com/kiharalab/CryoZeta).
import { useEffect, useState } from 'react'
import { BookOpen } from 'lucide-react'
import { CodeBlock } from '../../components/CodeBlock'
import { Button, Dialog, DialogContent, Segmented } from '../../components/ui'

const TABS = [
  { value: 'local', label: 'This computer' },
  { value: 'remote', label: 'Another computer over SSH' },
]

function Step({ number, title, children }) {
  return (
    <li className="flex gap-3">
      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-subtle text-xs font-semibold text-fg">
        {number}
      </span>
      <div className="min-w-0 flex-1 space-y-2">
        <h4 className="text-sm font-semibold text-fg">{title}</h4>
        {children}
      </div>
    </li>
  )
}

function Text({ children }) {
  return <p className="text-sm leading-relaxed text-muted">{children}</p>
}

function Code({ children }) {
  return <CodeBlock code={children} language="bash" wrap />
}

function Mono({ children }) {
  return <code className="rounded bg-subtle px-1 py-px font-mono text-[12.5px] text-fg">{children}</code>
}

/** Steps 1-4 of installing CryoZeta; run on the computer that will run the jobs. */
function InstallSteps({ start = 1, where }) {
  return (
    <>
      <Step number={start} title={`Check the GPU${where}`}>
        <Text>
          CryoZeta needs an NVIDIA GPU with compute capability 8.0 or newer and at least 32 GB of memory (a DGX Spark also
          works). This shows the GPUs and the CUDA version that the driver supports:
        </Text>
        <Code>nvidia-smi</Code>
      </Step>
      <Step number={start + 1} title="Install pixi">
        <Text>CryoZeta installs everything else it needs with pixi, which installs into your home folder:</Text>
        <Code>curl -fsSL https://pixi.sh/install.sh | bash</Code>
        <Text>
          Open a new terminal, then check that <Mono>pixi --version</Mono> is 0.84.2 or newer. An older pixi updates with{' '}
          <Mono>pixi self-update</Mono>.
        </Text>
      </Step>
      <Step number={start + 2} title="Download and set up CryoZeta">
        <Code>{'git clone https://github.com/kiharalab/CryoZeta.git\ncd CryoZeta\npixi run setup'}</Code>
        <Text>
          The setup takes about 15 minutes and downloads the model weights into <Mono>assets/</Mono>. If{' '}
          <Mono>nvidia-smi</Mono> shows a CUDA version below 13.2 (but 12.8 or newer), use{' '}
          <Mono>pixi run -e cu12 setup</Mono>. On an ARM computer such as a DGX Spark, use{' '}
          <Mono>pixi run -e cu13-arm64 setup</Mono>.
        </Text>
      </Step>
      <Step number={start + 3} title="Optional: run CryoZeta's example">
        <Text>This runs CryoZeta once on its bundled example, which shows that the GPU setup works:</Text>
        <Code>bash inference_demo.sh</Code>
        <Text>
          Then <Mono>pwd</Mono> prints the folder to enter in CryoPilot.
        </Text>
      </Step>
    </>
  )
}

function LocalGuide() {
  return (
    <ol className="space-y-5">
      <InstallSteps where="" />
      <Step number={5} title="Point CryoPilot at it">
        <Text>
          In Settings &gt; Modeling, set Run CryoZeta on to This computer. Paste the CryoZeta folder, click Check, and choose the
          GPUs CryoZeta may use. Check shows what is still missing, if anything.
        </Text>
      </Step>
    </ol>
  )
}

function RemoteGuide({ host }) {
  const target = host || 'user@gpu-server'
  return (
    <ol className="space-y-5">
      <Step number={1} title="Make an SSH key on this computer">
        <Text>
          CryoPilot connects to the other computer with an SSH key, never with a password, because it checks on each job every
          few minutes while you are away. Do this on the computer that runs CryoPilot, as the user that runs it. First see whether
          you already have a key:
        </Text>
        <Code>ls ~/.ssh/id_ed25519.pub</Code>
        <Text>If that file does not exist, make a key and press Enter at each question:</Text>
        <Code>ssh-keygen -t ed25519</Code>
        <Text>
          A key with a passphrase works only while an SSH agent holds it, which usually ends when you log out or restart. For a
          key without one, keep the file <Mono>~/.ssh/id_ed25519</Mono> private: anyone who has it can log in as you.
        </Text>
      </Step>
      <Step number={2} title="Let the other computer accept the key">
        <Text>This asks for your password on the other computer once, in your terminal:</Text>
        <Code>{`ssh-copy-id ${target}`}</Code>
        <Text>Without ssh-copy-id, this does the same:</Text>
        <Code>
          {`cat ~/.ssh/id_ed25519.pub | ssh ${target} 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'`}
        </Code>
      </Step>
      <Step number={3} title="Test the connection">
        <Text>
          The first connection asks you to accept the computer&apos;s host key; answer yes after you compare the fingerprint
          with the one your administrator gives you. Then this must finish without any question:
        </Text>
        <Code>{`ssh -o BatchMode=yes ${target} true`}</Code>
        <Text>
          For a different user name or port, or a short name, add the computer to <Mono>~/.ssh/config</Mono> and use the short
          name in CryoPilot:
        </Text>
        <CodeBlock code={'Host gpu-server\n  HostName gpu-server.example.edu\n  User me\n  Port 22'} language={null} />
      </Step>
      <Step number={4} title="Log in and install CryoZeta there">
        <Code>{`ssh ${target}`}</Code>
        <Text>
          Then follow steps 5 to 8 on that computer. It also needs Python 3.9 or newer (check with{' '}
          <Mono>python3 --version</Mono>) and access to the internet for the sequence alignments.
        </Text>
      </Step>
      <InstallSteps start={5} where=" on that computer" />
      <Step number={9} title="If CryoZeta needs a prepared environment there">
        <Text>
          On some computers, CryoZeta runs only after a module is loaded or a folder is added to PATH. Put those commands in a
          script on that computer, for example <Mono>~/cryozeta-env.sh</Mono>, and enter{' '}
          <Mono>source ~/cryozeta-env.sh</Mono> as the setup command in CryoPilot. Use full paths in it: SSH commands often do
          not read your login files.
        </Text>
      </Step>
      <Step number={10} title="Point CryoPilot at it">
        <Text>
          In Settings &gt; Modeling, set Run CryoZeta on to Over SSH. Enter the SSH host and the CryoZeta folder on that
          computer, and click Check. Check connects, looks at Python, the CryoZeta folder, and the alignment server from there,
          and lists that computer&apos;s GPUs, so you can choose the ones CryoZeta may use.
        </Text>
      </Step>
    </ol>
  )
}

/** A button that opens the guide on the given tab ("local" or "remote"). */
export function CryoZetaSetupGuide({ tab = 'local', host, label = 'Setup guide', variant = 'secondary', size = 'md' }) {
  const [open, setOpen] = useState(false)
  const [shown, setShown] = useState(tab)
  useEffect(() => {
    if (open) setShown(tab)
  }, [open, tab])
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <Button icon={BookOpen} variant={variant} size={size} onClick={() => setOpen(true)}>
        {label}
      </Button>
      <DialogContent
        title="Run CryoZeta yourself"
        description="Install CryoZeta on this computer or on another one, then point CryoPilot at it."
        width="max-w-2xl"
      >
        <div className="px-5 pt-3">
          <Segmented ariaLabel="Where CryoZeta runs" value={shown} options={TABS} onChange={setShown} />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-5 pt-4">
          {shown === 'local' ? <LocalGuide /> : <RemoteGuide host={host} />}
        </div>
      </DialogContent>
    </Dialog>
  )
}
