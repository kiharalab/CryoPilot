# CryoPilot web application

A local web interface for the two agents in this repository:

- **Reconstruction**: drives `reconstruction_agent/harness.py` (CryoSPARC single-particle processing).
- **Modeling**: drives the modeling agent in `modeling_agent/` (CryoZeta model building, VESPER fitting
  and handedness checks, Q-scores, residue-wise DAQ, Phenix and Rosetta refinement, and PyMOL overlays).

Each project holds any number of sessions of both kinds. A session is a conversation with an agent:
you start it, follow its reasoning, steps, and results as they come in, and steer or stop it
from the message box. A workbench next to the conversation has a Mol* viewer, the maps from the
CryoSPARC jobs of a reconstruction session, the DAQ profile of a model, sequence and alignment views,
and the project files, over a terminal on the server computer. The modeling agent can show files in
these panels and read what they show.

## Start it

From the repository root, after `./setup.sh`:

```bash
.venv/bin/python app/serve.py
```

The first run builds the frontend if `app/frontend/dist` is missing or older than its sources (Node.js
20.19 or newer is required); later runs reuse the build. The server binds to `127.0.0.1:8790`, prints an access
link (`http://127.0.0.1:8790/?token=...`), and opens it in a browser tab.

Options: `--port`, `--host`, `--no-open`, `--no-auth`, `--rebuild`, `--dev` (auto-reload the API).
Commands: `start`, `stop`, `restart`, `status`, `log`, `password` (see below).

### Access token

CryoPilot runs on the CryoSPARC computer, which other people often log in to, and the app can start
agents, browse files, and open a terminal. Like Jupyter, the server therefore answers only browsers
that know a token. `serve.py` creates one at startup (or uses `CRYOPILOT_TOKEN`) and puts it in the
printed link (`CRYOPILOT_TOKEN` must be at least 22 characters). Opening the link swaps the token for
an HttpOnly, SameSite=Strict cookie that is valid until the server restarts; the browser that
`serve.py` opens gets a one-time code instead, so the token never appears on a command line. You can
also paste the link into the sign-in screen. `--no-auth` turns the token check off; use it only on a
computer that no one else can log in to, and only with the default `--host`. The token is removed
from the environment of agent processes and terminals.

### Shared password and background server

For a server that others reach over the network, `app/serve.py password` (`cryopilot password` in the
binary) stores a salted scrypt hash in `APP_HOME/password.json` (mode 0600). Once it exists, the server
asks for that password instead of a token, and no token is made or printed. The cookie is an HMAC of
the hash under a secret kept in `APP_HOME/cookie_secret`, so sign-ins survive a restart and a new
password signs every browser out. The password works only on the sign-in screen, not in an
`Authorization` header.

`start`, `stop`, `restart`, `status`, and `log` (in `service.py`) run the server in its own session,
detached from the terminal, like `cryosparcm`. `start --lan` binds to `0.0.0.0`. The address is saved
in `APP_HOME/server.json`, the process ID and computer name in `APP_HOME/server.pid`, and the output in
`APP_HOME/server.log`. A background server always needs the password. Because the home folder can be
shared between computers, the commands act only on the computer that started the server.

In both modes the server answers only requests addressed to `localhost`, `127.0.0.1`, `::1`, or the
`--host` it was started with, and refuses changes and WebSocket connections that come from another
web page. Add other host names (for a reverse proxy, for example) to `CRYOPILOT_ALLOWED_HOSTS`, comma
separated; `--host 0.0.0.0` turns the host check off.

### First run and sign-in

First-run setup covers the license, a hosted API key or local model, CryoSPARC
(URL, email, and password), the CryoZeta account on the Kihara Lab EM server, the processing guide, and
a check of the programs the modeling agent needs. On a computer that is not Linux the CryoSPARC step can
be skipped, because the reconstruction agent runs only on the computer where CryoSPARC is installed.
Agreeing to the license is saved in the app database (`license_accepted`), so on a shared server one
person agrees for everyone. An install set up under an earlier license shows the agreement once on its
own before the workspace.

Both agents start on the provider chosen in that step: GPT-5.5 with OpenAI, `claude-sonnet-5-5` with
Anthropic, `gemini-4-neon` with Google Gemini. To use another provider's models as well, add its key in
**Settings > Accounts**.

For local inference, install [Ollama](https://ollama.com/download) on the computer running CryoPilot.
Choose **Local** during setup or open **Settings > Local models**. Connect to an existing server
on port 11434 or let CryoPilot manage a separate server on 11435. Managed mode uses the
`ollama` executable on PATH or `CRYOPILOT_OLLAMA_BIN`. Choose GPUs before starting it.
Leave them unselected for automatic placement. Host GPU restrictions take precedence.
The optional model directory must already exist on the host and support memory mapping.
Leave it blank to use `OLLAMA_MODELS` or the Ollama default.

In **Discover**, choose a Muse Glimmer, Gemma or Qwen variant, or enter a tool-capable
Ollama tag. **Installed → Test** verifies a tool call without executing generated code.
Use **Add to picker** to make a model available and **Set default** to use it for both agents.
In **Runtime**, choose a GPU and context length. Keep output tokens
below the context length. A larger window needs more memory. To run either CLI against
a running server, use `--model ollama/gemma4:31b`. For a custom port or context, set
`CRYOPILOT_OLLAMA='{"port":11435,"context":49152}'` in the CLI environment.
Local inference needs no hosted model key. Downloads and external tools still use their own services.

URLs, emails, and user names are saved in the app database. Passwords and the API keys stay in the
server's memory, unless you turn on **Remember passwords on this computer**. They are then written to
`~/.cryopilot/app/credentials.json` with mode 0600. When the server restarts without remembered
passwords, a sign-in screen asks for them again. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `CRYOSPARC_BASE_URL`,
`CRYOSPARC_EMAIL`, `CRYOSPARC_PASSWORD`, `CRYOZETA_BASE_URL`, `CRYOZETA_USERNAME`, and
`CRYOZETA_PASSWORD` in the server environment are used as defaults. An agent process reads the
credentials when it starts, so stop and resume a running session after you change them.

### CryoZeta on this computer or over SSH

CryoZeta jobs go to the Kihara Lab EM server unless **Run CryoZeta on** in **Settings > Modeling**
is set to **This computer** or **Over SSH**. Then new jobs run on a CryoZeta installation of your
own, and the EM server sign-in is not needed. Both choices have the CryoZeta folder (a checkout
after `pixi run setup`), the GPUs CryoZeta may use, and the ColabFold MMseqs2 server that builds
the MSAs (the public `https://api.colabfold.com` by default). **Check** looks for the scripts, the
weights, a pixi environment, and pixi, and lists the GPUs from `nvidia-smi`; it runs nothing on a
GPU. A job already submitted finishes where it started, whatever the setting is later. Job folders
are in `cryozeta_jobs/` of the modeling workspace root, and the run report names a local
installation in its software list and Methods paragraph. **Setup guide** in the same section walks
through both: checking the GPU, installing pixi and CryoZeta, and, for another computer, making an
SSH key, copying it there, and testing the connection.

**Over SSH** runs the jobs on another computer: any computer that this one reaches with `ssh` and a
key, and that has CryoZeta, an NVIDIA GPU, Python 3.9 or newer, and access to the MSA server. The other settings are the SSH
host (a name from `~/.ssh/config`, `user@host`, or `ssh://user@host:port`), a work folder there
(default `~/.cryopilot/cryozeta_remote`), the Python command there (default `python3`), and an
optional setup command that runs there before each command, in the shell that ssh starts (for
example `source ~/cryozeta-env.sh`; that shell often does not read login files). CryoPilot runs `ssh` with `BatchMode=yes`, so it never asks for an SSH
password or accepts an unknown host key: `ssh <host>` must already work without a prompt. Nothing
is installed there; CryoPilot sends its job runner over the same connection. **Check** connects,
checks Python, the folder, and the MSA server from there, and keeps the result, so the settings know the computer is
ready without connecting each time. The MSA search runs on that computer, and only the candidate
models and the logs come back.

The settings reach the modeling agent as `CRYOZETA_MODE` (`server`, `local`, or `remote`),
`CRYOZETA_LOCAL_PATH`, `CRYOZETA_LOCAL_GPUS`, `CRYOZETA_MSA_SERVER`, `CRYOZETA_REMOTE_HOST`,
`CRYOZETA_REMOTE_PATH`, `CRYOZETA_REMOTE_GPUS`, `CRYOZETA_REMOTE_WORKDIR`, `CRYOZETA_REMOTE_PYTHON`,
and `CRYOZETA_REMOTE_SETUP`.

### Processing guides

The reconstruction agent follows one of two processing guides in `reconstruction_agent/guides/`: the general guide
(`cryoem-data-processing.md`, the default) or the experimental self-evolution summary
(`self-evolution-summary.md`), which is for now the general framework written for CryoSPARC v5.0.
Choose the default in **Settings → Reconstruction**, or for one session in the new-reconstruction
screen. The server passes the choice to the agent as `CRYOEM_GUIDE`, the variable `harness.py` reads.
A session keeps its guide when it is resumed; a session imported from the terminal resumes with the
general guide, the harness default, unless the import names another.

### Continuing a project

In the new-reconstruction screen, **Existing project** starts a session that continues a CryoSPARC
project you or an earlier session started, for example after a failed run. Choose the project from
your CryoSPARC projects (`GET /api/cryosparc/projects`) or type its UID. The agent imports nothing:
it works in a new workspace in that project, surveys the jobs already there, and then continues from
them. It cannot queue, change or delete jobs outside its own workspace. Earlier sessions for the
project in the harness session database pass their last notes to it. This is the same as
`harness.py --from-project` in the terminal. The **Maps** tab shows the new workspace's jobs only.

### Following up while an agent works

Use **Steer** for an instruction that changes the current task. The agent reads it at a
safe point between steps. It won't cancel a command or external job already in progress.
If the turn ends first, the instruction becomes a follow-up. Use **Queue** to start a
separate turn after the current one finishes.
On iPhone, tap the queue button to queue your message, or touch and hold it to choose **Steer now**.

The server saves pending messages with the session. You can review them from either
device, remove a waiting message, or promote it to a steer. After a stop, failure, or
server restart, check the remaining messages before resuming the queue.

When the agent asks a structured question, choose an option or type your own answer.
The question stays open across devices until answered. A queued instruction cannot
answer it, and a late response from another device cannot answer a different question.

Open a **Side chat** to ask about the session without giving the main agent instructions.
It uses recent conversation context and the session's model. It cannot run tools.
Its replies stay separate unless you add one to the main draft and send it. Hosted
side chat requests count toward the session's spending limit.

### Cost and spending limit

Each driver reports the tokens of every model response as a `usage` event (`harness.on_model_usage` in
the reconstruction agent, the modeling harness's `usage` event in the modeling driver). The server prices each
response with `app/server/pricing.py`, which holds the providers' list prices and the date they were
checked, and adds it to `session_usage` in the app database. A model without a listed price shows
tokens only, and the spending limit cannot apply to it.

A session copies the default limit from **Settings → Spending** when it starts; the cost figure in the
message box changes it for that session. When the total reaches the limit, the server sends the driver
`{"op": "pause"}`. The driver holds its next model request (`protocol.RunGate`, called from
`harness.before_model_request` and from the modeling harness's `before_model_request` hook), so a tool or
CryoSPARC job under way finishes first and the agent keeps all of its state. Raising the limit sends
`{"op": "resume"}`. The server refuses a new message or a resume while a session is over its limit.

### Alerts

On iPhone, open **Settings → Notifications** to choose which run alerts to receive.
When the app is open, it can receive alerts through the paired connection. Background
alerts require Apple push notifications on the relay and a signed app with the Push
Notifications capability. Push alerts contain a generic message and routing IDs.
Session names, file paths and conversation text stay out of the push payload.
Tap a notification to open its session.

**Settings → Alerts** sends an alert to a webhook or by email (`app/server/alerts.py`) when a run
finishes, asks a question, fails, or pauses at its limit. Structured questions trigger a
question alert. For ordinary replies, the last paragraph still helps identify questions.
A finished turn under 2 minutes does not
alert; a stop from the app never does. Alerts are sent on their own thread with two retries, and a
failure goes to the session's **Agent output** log. The webhook address and the mail password are
secrets like the API keys: never sent to the browser or the agents. An alert links to
`<server>/?session=<id>`, which opens that session after sign-in.

### Run report and transcript

**Run report and transcript** in the session menu builds a report from the records (`app/server/report.py`),
with no model call. For a reconstruction it chooses the final refinement (marked as final in
CryoSPARC, else named in the agent's last message, else the best resolution), follows its parents
to list only the jobs that led to it, and reads each job's set parameters (`params_spec`) from
`job.json`, its FSC values for each mask, and the jobs run on its result. For modeling it chooses the
model the last message names and reports the validation of that same file (matched by checksum). Both
end with a draft Methods paragraph, the software versions, and the cost. `transcript.md` and
`transcript.jsonl` export the whole conversation, including sub-agents, without embedded images.

### Experimental features

Settings > Experimental turns on features that are still being tested. Today that is web search and
page reading for the reconstruction agent (`reconstruction_agent/web_tools.py`): `web_search` reads
DuckDuckGo's HTML results for the web and the Europe PMC REST API for papers, and `web_fetch` reads one
public page and turns its HTML (or a Europe PMC full-text XML article) into plain text, in parts for long
pages. Neither service needs a key. A new session records the setting in its config (`experimental`),
keeps it when it resumes, and the server passes `CRYOPILOT_WEB_TOOLS=1` or `0` to the driver, so a value
exported in the server's environment cannot turn it on. The harness adds the two tools only then. Every
result is marked as untrusted web content, and `web_fetch` refuses addresses that resolve to this
computer or a private network, also after a redirect, so a page cannot steer the agent to CryoSPARC or
other lab services. The run report lists the feature under Software.

### RELION

Settings > Reconstruction > RELION lets the reconstruction agent run RELION jobs beside CryoSPARC: Blush
refinement, 3D classification without alignment, Bayesian polishing, CTF refinement, and multi-body
refinement (`reconstruction_agent/relion_runner.py`). When RELION is on for a session, the agent's
instructions also hold the RELION guide (`RELION_HELP` in `reconstruction_agent/relion_repl.py`): the
`rln` methods, and when and how to use each RELION strategy. Results come back to the CryoSPARC project
as jobs: External jobs and import jobs, which the job list and the map viewer show like any other job.
The app reads a map only from inside the CryoSPARC project folder, so the files that those jobs record
must be there.

The setting (`relion`) has a switch that is on by default, a setup command that runs before each RELION
program (for example `module load relion/5.1.1`; empty when RELION is on `PATH`), a work folder (empty
means a `relion` folder inside each CryoSPARC project), and the GPUs RELION may use (the same picker as
for CryoZeta; with none chosen, all). **Check** (`POST /api/settings/relion/check`) runs
`relion_runner.check_installation` in a login shell with the command in the field, saved or not, and
shows the RELION version and whether Blush and MPI are available; its GPU list, with the free memory of
each, fills the picker. A new session runs the same check (`state.relion_for_new_session`): when the
switch is on and RELION is found, the session records the setting in its config (`relion`) and keeps it
when it resumes. On a computer without RELION the session runs without it. A saved setup command that
does not give RELION stops the start with a message. The server passes `CRYOPILOT_RELION=1` or `0` to the
driver with `CRYOPILOT_RELION_SETUP`, `CRYOPILOT_RELION_DIR`, and `CRYOPILOT_RELION_GPUS`, and drops
those three names from the environment the driver inherits, so a value exported in the server's
environment cannot turn RELION on or change it. The run report lists RELION under Software.

## Maps from CryoSPARC

The **Maps** tab lists the jobs of a reconstruction session's CryoSPARC workspace with their maps and
resolutions. When you are signed in to CryoSPARC, the server reads the jobs through cryosparc-tools.
Otherwise it reads `job.json` from the project folder, because the server runs on the CryoSPARC computer.
Map files are served from the project folder (or downloaded through cryosparc-tools when the folder is
not readable). Maps larger than 256 voxels a side open as a binned preview, cached under
`~/.cryopilot/app/cache/`; **View at full resolution** and **Download** use the original file.

**Use for modeling** attaches a map to a new modeling session. The server copies the map into the
project's modeling workspace (`data/P61_J29_map_sharp.mrc`, for example), because the modeling agent's
functions refuse paths outside their workspace, and adds the job, map type, resolution, and pixel size to
the agent's request.

## Workflow graph

`GET /api/sessions/{id}/workflow` returns one reconstruction session as a graph of nodes and edges for
the **Workflow** tab. The nodes come from three sources:

- CryoSPARC jobs of the session's workspace, read the same way as for the Maps tab. A parent job outside
  the workspace is a stub.
- RELION jobs that the agent ran through `rln`, read from the job records in the project's `relion`
  folder (`relion_bridge.list_records`). Records of other sessions of the same project are left out.
- Code steps: the agent's own analysis code from the transcript. A `run_code` or `run_and_wait` call is a
  code step when it makes no job through `csw` or `rln`, and it writes a file, makes an External job, or
  has 12 or more lines that use numpy, matplotlib, mrcfile, or scipy. Consecutive steps with the same
  links are one node. A call whose result names an External job that it made is also a code step, even
  when it manages other jobs too. Each step keeps what the agent wrote just before the call (its
  reasoning summary or message), and the first sentence of that note is the node's title. Each request
  reads only the transcript rows that are new since the last one.

There are three edge kinds. A `data` edge is recorded data flow: CryoSPARC parents, RELION inputs,
exports from CryoSPARC to RELION, and RELION results returned to CryoSPARC. A map in the `relion/Maps`
folder counts as an export only when it is a link into a `J<n>` folder of the project; its name is not
used. A `reference` edge links a
job to a code step that names it, or a code step to the External job it made. An `after` edge places a
code step that names no job after the last job the agent touched. It shows position in time, not an
input. A code step without a result is `running` while the session runs, and `unknown` after it stops.

A source that cannot be read, or that cannot be drawn, gives a warning in `sources`, and the graph
comes back without it. A RELION record that cannot be read or drawn is counted in the warning. The
route is read-only: it writes nothing to the CryoSPARC project folder, the `relion` folder, or the
session database. It is outside the agent, which never sees it. The code is in
`app/server/workflow_graph.py`, where `build_graph` is a pure function that a script can call.

## Where things live

| What | Path |
| --- | --- |
| App state (projects, sessions, queues, questions, side chats, modeling events, logs, usage, settings) | `~/.cryopilot/app/app.sqlite3` |
| Remembered passwords (only when turned on) | `~/.cryopilot/app/credentials.json` |
| Uploads and reconstruction run folders | `~/.cryopilot/app/projects/<slug>/` |
| Map previews, downloaded maps, CryoSPARC images | `~/.cryopilot/app/cache/` |
| Reconstruction transcripts | `~/.cryopilot/sessions.sqlite3` (the harness database, shared with the CLI) |
| Modeling agent conversation and state, for resuming | `~/.cryopilot/app/modeling_harness.sqlite3` (the modeling harness database; the chat transcript is in `modeling_events` in `app.sqlite3`) |
| Modeling workspace per project | `modeling_agent/workspaces/<slug>/` (`~/.cryopilot/app/modeling/workspaces/<slug>/` in the binary) |

Set `CRYOPILOT_APP_HOME` to move the app state, and `CRYOPILOT_SESSION_DB` to point at a different
harness database.

CryoPilot 0.7.0 upgrades each harness database to schema version 3 when it opens it.
This preserves existing sessions and records which messages reached the agent.
Older releases cannot open version 3. If you might need to downgrade, stop the
app and CLI and back up the databases together before upgrading.

## Code

Server (`app/server/`):

| Module | Contents |
| --- | --- |
| `main.py` | App setup, projects, sessions, transcripts, the event stream, and the built frontend |
| `state.py` | Shared objects: database, event bus, agent processes, credentials, settings helpers |
| `auth.py`, `password.py` | Access-token and password middleware, the sign-in routes, and the stored password hash |
| `credentials.py` | API key and passwords, in memory or remembered |
| `routes_setup.py`, `guides.py` | License agreement, first-run setup, settings, connection tests, processing guides |
| `routes_cryosparc.py`, `cryosparc_jobs.py`, `cryosparc_bridge.py`, `volumes.py` | CryoSPARC jobs, maps, previews, and job images |
| `workflow_graph.py` | The workflow graph: CryoSPARC jobs, RELION jobs, and the agent's code steps |
| `attachments.py` | Copies attached maps and files into the modeling workspace |
| `routes_files.py`, `files.py` | Project file roots, browsing, previews, uploads, server path completion |
| `routes_daq.py`, `daq.py` | DAQ results, per-residue scores, and DAQ-coloured models |
| `routes_workbench.py`, `workbench.py` | The stored panel state of each session, and the modeling agent's panel requests (show, read, snapshot) |
| `sequences.py` | Reads FASTA sequences and A3M, Stockholm, Clustal, and aligned FASTA alignments |
| `routes_terminal.py`, `terminal.py` | Terminals (PTY) over WebSocket |
| `trace.py` | Read-only view of the harness transcripts |
| `drivers/` | One long-lived driver process per agent session |

Frontend (`app/frontend/src/`, React 19, Tailwind CSS 4, zustand):

| Folder | Contents |
| --- | --- |
| `lib/api.js` | Every server endpoint, with the shape of its response |
| `store/app.js` | App state: projects, the current view, layout, viewer requests, notifications |
| `layout/` | The window: sidebar, conversation column, workbench, and terminal, with resizable dividers |
| `components/` | Shared UI: buttons, menus, dialogs, the message box, Markdown, code blocks |
| `features/` | One folder per feature: `auth`, `setup`, `settings`, `home`, `new`, `attachments`, `project`, `chat`, `viewer`, `daq`, `maps`, `files`, `sequences`, `workbench`, `terminal`, `logs` |

Mol* is used as the prebuilt viewer bundle (`public/molstar/`, copied from the `molstar` package before
each build) and driven through `viewer.plugin`.

## How the agents run

`app/server/drivers/` contains one long-lived driver per agent kind. The server starts a driver
subprocess per active session and talks to it with JSON lines on stdin/stdout; stderr becomes the
session's **Agent output** log.

- `reconstruction_driver.py` imports `harness` and runs the same sequence as `harness.main`, but takes
  the manifest as JSON instead of terminal prompts, and stays alive between chat turns so the persistent
  Python REPL and the authenticated CryoSPARC connection survive. Each chat message becomes a
  continuation turn. The transcript is persisted by the harness in the shared session database, and the
  app reads the trace from there, so sessions started from the terminal can be imported into a project
  and continued in the app.
- `modeling_driver.py` runs inside `modeling_agent/.venv` and runs `modeling_agent/modeling_harness.py`,
  a recursive language model like the reconstruction harness: the model has `run_code` (Python in one
  persistent namespace that holds the modeling functions) and `view_image`, and agent code can call
  `rlm(task)` to give a sub-task to a sub-agent. All three providers go through
  `reconstruction_agent/llm_client.py`, and the agent's conversation is kept with `session_store.py` in
  `modeling_harness.sqlite3`, so a session resumes after a restart of the app with its conversation
  (its Python variables are lost). The driver sends each step when it finishes: code steps with the
  function steps inside them, sub-agent work nested under its call, and images. It moves API keys and
  passwords out of the process environment before agent code runs. Modeling sessions made before 0.6.0
  are view-only; a new session in the same project sees the same files.

Stopping a turn sends `SIGINT` to the driver, which the harness already handles as a checkpointed
interruption. In a modeling session it also ends the shell commands the agent is running. A stopped session resumes when you send it a message. A driver that exits on its own
(killed, out of memory) puts its session in the error state, and a server start settles sessions
that the last server left working or paused.

## Compiled executable

A compiled Linux x86_64 executable of CryoPilot is available from <https://cryopilot.vercel.app>. It is
one file that holds both agents, this web application, the DAQ model, and ripgrep, and it needs
no Python or Node.js. On first start it unpacks itself into `~/.cache/cryopilot/`. The code
here supports that build: when the server runs compiled (`config.PACKAGED`), it starts agent processes
by running its own executable, and it moves the modeling sandbox from `modeling_agent/` to
`~/.cryopilot/app/modeling/`, passing it to the agent as `MODELING_AGENT_SANDBOX`.

### Building a release

Run the release tools from the root of the same CryoPilot checkout used for development.
Release builds require Node.js, Docker, and one lab-provided Linux x86_64 VESPER wheel
in `packaging/wheels/`. Keep its original filename. Git ignores this directory.
Running from source and testing the application do not require this wheel.

```bash
packaging/build_linux.sh
```

This uses [the build image](../packaging/Dockerfile) and [pinned dependencies](../packaging/requirements.lock).
The executable, checksum, and user guide go into `build/linux-x86_64/`.
For a Linux build host with Apptainer, set `CRYOPILOT_BUILD_SSH` and
`CRYOPILOT_BUILD_DIR` (an absolute path on that host), then run
`packaging/build_remote.sh`. Use a host approved to receive the wheel. The script
copies Git-tracked sources, the built frontend, ripgrep, and the wheel to the host.
Keep machine-specific SSH settings outside version control.

For a release, check that `app/version.py`, `install.sh`, `app/frontend/package.json`,
and the newest entry in `CHANGELOG.md` agree. Generate the website's update manifest
from the finished binary and that changelog.

```bash
version=$(.venv/bin/python -c 'from app.version import VERSION; print(VERSION)')
packaging/make_releases_json.py "build/linux-x86_64/cryopilot-$version-linux-x86_64" build/releases.json
```

The build and manifest commands only prepare files. Publish the manifest after the
matching executable and checksum are available for download.

## Development

```bash
.venv/bin/python app/serve.py --dev --no-open   # API with auto-reload on :8790
cd app/frontend && npm run dev                  # Vite on :5174, proxies /api (and the terminal WebSocket)
```

Open `http://127.0.0.1:5174` and paste the printed access link into the sign-in screen.
`CRYOPILOT_ALLOW_RECONSTRUCTION=1` lets the reconstruction agent start on a computer that is not Linux,
for development against CryoSPARC project folders that are mounted locally.

```bash
.venv/bin/python -m pytest app/tests -q
```

Everything for the app is under `app/`; the agents themselves are not modified.
