CryoPilot
=========

CryoPilot runs as a small web server on your machine. You use it from a web
browser. It is one executable file that holds both agents, the web
application, the DAQ model, and ripgrep.

Start
-----

    chmod +x cryopilot-<version>-linux-x86_64
    ./cryopilot-<version>-linux-x86_64

The first start unpacks the program, about 1.3 GB, into
~/.cache/cryopilot/<version>-<build>/, which takes 10 to 30 seconds. Later
starts use that folder and begin at once. To unpack somewhere else, set
CRYOPILOT_CACHE (or XDG_CACHE_HOME) to an absolute path with enough space.
Several copies can start at the same time; one unpacks and the others wait.

The server prints an access link (http://127.0.0.1:8790/?token=... by
default) and tries to open it in a browser tab. The first time, CryoPilot asks
you to accept its license, choose a local or hosted model, configure your
CryoSPARC and CryoZeta accounts and choose a processing guide for reconstruction.

Options:
    --port N      Use another port (also CRYOPILOT_APP_PORT). Each user on a
                  shared machine needs a different port.
    --no-open     Do not open a browser.
    --no-auth     Do not ask for the access token. Use this only on a computer
                  that no one else can log in to.
    --version     Print the version.

The token in the link keeps other users of the machine out of your sessions.
A new token is made each time the server starts; set CRYOPILOT_TOKEN to keep
the same link.

Run an agent in the terminal
----------------------------

    cryopilot reconstruct --help
    cryopilot model --help

The modeling command stores its workspaces and sessions under
~/.cryopilot/modeling/ by default. Set MODELING_AGENT_SANDBOX to use a
different folder. Reconstruction sessions use ~/.cryopilot/sessions.sqlite3
by default. Both commands accept --session-db and --resume.

Use it from your laptop when CryoPilot runs on a remote Linux machine
---------------------------------------------------------------------

The server listens only on 127.0.0.1, so other people on the network cannot
reach it. To use it from your laptop, forward the port over SSH:

    ssh -L 8790:127.0.0.1:8790 you@workstation

Then open the printed link in the browser on your laptop.

Run it for your lab, like CryoSPARC
-----------------------------------

CryoPilot can run in the background, so people on your network open it by
the computer's name and sign in with one shared password:

    cryopilot password        choose the password everyone signs in with
    cryopilot start --lan     start in the background on port 8790

start prints the links to share, for example http://workstation:8790. The
server keeps running after you log out, until you stop it or the computer
shuts down.

    cryopilot stop            stop it (agent runs in progress stop too)
    cryopilot restart         stop and start again; run it after a new password
    cryopilot status          show whether it runs and the links to open
    cryopilot log [-f]        show the log (~/.cryopilot/app/server.log)

Without --lan, start answers only on this computer; use ssh -L as above.
Everyone who signs in shares your projects, settings, API key, and
CryoSPARC login, and can use the terminal, which runs as your user. Give the
password only to people you trust with that account. The connection is plain
HTTP, as in a default CryoSPARC installation, so use it only on a network you
trust. To start CryoPilot when the computer boots, run cryopilot start --lan
from a systemd service or an @reboot cron job.

Update
------

CryoPilot checks for a newer version when it starts and then once a day. To
check at once, click Check for updates in Settings > About. When there is a
newer version, CryoPilot says so in the app and in its terminal. Click Update in
the app, or run:

    cryopilot update          show what changed and install it (--yes: do not ask)
    cryopilot update --check  only show what changed

An update replaces the program and removes the unpacked files of older versions
when nothing runs from them any more. Projects, sessions, and settings stay as
they are. The download is checked against its published checksum, and the new
version must start, before anything changes; a failed update leaves your current
version as it was. A CryoPilot that is already running keeps the old version
until you restart it. The app's Restart button waits until no agent is running.

The check reads cryopilot.vercel.app/releases.json and sends nothing else. An
update tells the website the new version, so that we can count installs, unless
CRYOPILOT_NO_ANALYTICS=1 is set. To turn the check off, set
CRYOPILOT_NO_UPDATE_CHECK=1 before you start CryoPilot.

Credentials
-----------

- For a local model, install Ollama on the CryoPilot host. Choose Local in
  setup or open Settings > Local models. Connect to Ollama or start a managed
  server, then choose a model in Discover. In Installed, test the model and set
  it as the default. To use an existing Ollama server on port 11434 from either
  CLI, pass --model ollama/qwen3.5:4b after downloading that model. Local
  inference needs no API key. External tools still use their own services.
- For a hosted model, choose OpenAI, Anthropic or Google (Gemini) and enter
  its API key when CryoPilot asks, or export OPENAI_API_KEY,
  ANTHROPIC_API_KEY, or GEMINI_API_KEY before you start CryoPilot. To use more
  than one provider, add the other keys in Settings > Accounts.
- CryoSPARC: enter the URL, email, and password when CryoPilot asks, or later
  in Settings. Alternatively, set CRYOSPARC_BASE_URL, CRYOSPARC_EMAIL, and
  CRYOSPARC_PASSWORD before you start CryoPilot.
- CryoZeta (Kihara Lab EM server, used for modeling): enter it the same way,
  or set CRYOZETA_USERNAME and CRYOZETA_PASSWORD. To run CryoZeta yourself
  instead, install it (github.com/kiharalab/CryoZeta, then pixi run setup)
  and set "Run CryoZeta on" in Settings > Modeling to "This computer", or to
  "Over SSH" for another computer that this one reaches with ssh and a key
  (that computer needs Python 3.9 or newer). Choose its folder and the GPUs it
  may use there. It needs an NVIDIA GPU with about 30 GB free, and it sends
  the protein sequences to a ColabFold server (api.colabfold.com by default)
  for the MSAs. Settings > Modeling > Setup guide walks through installing
  CryoZeta and setting up the SSH key.

Passwords stay in memory, unless you turn on "Remember passwords on this
computer". CryoPilot then keeps them in ~/.cryopilot/app/credentials.json,
which only your user account can read.

Cost, alerts, and reports
-------------------------

Local sessions show generation speed and memory use. For hosted models,
the message box shows what a session has cost so far, estimated from the
providers' list prices. Settings > Spending sets a limit for new sessions, and
you can change it for one session from the cost figure. A session that reaches
its limit pauses before its next model request; raise the limit to continue.

Settings > Alerts sends a message to a webhook (Slack, Discord, Mattermost, or
Google Chat) or by email when a run finishes, asks a question, fails, or pauses.
An alert gives the session and project names, the time, the cost, and a link to
the server; the agent's last message goes along only if you turn that on.
Nothing is sent until you add a destination. CRYOPILOT_ALERT_WEBHOOK_URL and
CRYOPILOT_ALERT_SMTP_PASSWORD can hold the webhook address and mail password.

Settings > Experimental turns on features that are still being tested. Today
that gives new reconstruction sessions web search (DuckDuckGo, and Europe PMC
for papers) and page reading. Queries go to those services, and the pages the
agent reads see this computer's address. Nothing is searched while it is off.

Settings > Reconstruction > RELION lets new reconstruction sessions run RELION
jobs beside CryoSPARC: Blush refinement, 3D classification without alignment,
Bayesian polishing, CTF refinement, and multi-body refinement. Results come
back to the CryoSPARC project as jobs. "Use RELION" is on by default, and a
session uses RELION only when it is found at the session's start. RELION must
be installed on this computer, where CryoSPARC runs. Give the command that
loads it, for example "module load relion/5.1.1" (leave it empty if RELION is
already on PATH), and click Check to see the RELION version and the GPUs. You
can also set the folder for RELION's files and the GPUs it may use. A change
applies to sessions you start after it.

The Workflow tab beside the viewer shows a reconstruction session as one
graph: its CryoSPARC jobs, its RELION jobs, and the analysis steps the agent
did in its own code. An arrow shows which job's data went into which job.
Click a card for its details. The tab only shows the run, and the agent does
not see or use it.

"Run report and transcript" in a session's menu shows the final map or model,
its FSC or validation numbers, the jobs and their parameters, the software
versions, the cost, and a draft Methods paragraph, and downloads the report
and the whole conversation.

External programs for modeling
------------------------------

Install these yourself. Settings shows which ones CryoPilot found.

- PyMOL: on PATH, or set PYMOL_EXECUTABLE.
- ChimeraX: on PATH, or set CHIMERAX_EXECUTABLE.
- Phenix and Rosetta: for refinement. Set PHENIX_BIN, ROSETTA_BIN, and
  ROSETTA3_DB if they are not found.
- VESPER is included, with the NVIDIA libraries for its CUDA backend.
  It fits models into maps on an NVIDIA GPU (RTX 20 series or newer, with a
  driver for CUDA 13) and on the CPU otherwise. Set VESPER_BACKEND to cpu,
  cuda, or vulkan to choose the backend.
- ripgrep is included. An rg on PATH is used before the included one.
- bash: the modeling agent runs its shell commands with it.

Where data is kept
------------------

Everything is under ~/.cryopilot/app (set CRYOPILOT_APP_HOME to move it):
projects, sessions, uploads, and modeling workspaces
(~/.cryopilot/app/modeling/workspaces). Reconstruction transcripts are in
~/.cryopilot/sessions.sqlite3. The unpacked program is in
~/.cache/cryopilot/<version>-<build>/. Each new download unpacks into a new
folder; delete old folders while CryoPilot is stopped. THIRD_PARTY_NOTICES.txt
in that folder lists the licences of the components the program contains.

Stopping CryoPilot
------------------

Press Ctrl-C in the terminal where it runs, or send it SIGTERM. It stops the
agent processes (a reconstruction agent saves its checkpoint) and exits.

System requirements
-------------------

Linux x86_64 with glibc 2.28 or newer (RHEL/Rocky/Alma 8+, Ubuntu 20.04+,
Debian 10+). DAQ runs on the CPU in this build; it takes about two minutes
for a 3 Å map of a 300-residue model on a 48-core computer.

License
-------

CryoPilot is free for noncommercial use under the PolyForm Noncommercial
License 1.0.0: academic and other noncommercial research, teaching, and
personal study. Universities, research institutes, and government labs may
use it whatever their funding. LICENSE in the unpacked folder has the full
terms.

For commercial use, contact Daisuke Kihara (dkihara@purdue.edu).
