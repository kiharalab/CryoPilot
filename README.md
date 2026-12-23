# CryoPilot

CryoPilot is a system of two language-model agents that takes single-particle cryo-EM data from raw movies or micrographs to a refined atomic model.

- **Website and compiled binary:** <https://cryopilot.vercel.app>
- **Maps, atomic models, and agent session records from the paper:** <https://kiharalab.org/CryoPilot/cryopilot_data.tar.gz>
- **Paper:** Punuru, P., Klose, T. & Kihara, D. Agentic cryo-EM structure determination with CryoPilot (in submission).

## Contents

- [Overview](#overview)
- [Repository contents](#repository-contents)
- [System requirements](#system-requirements)
- [Installation guide](#installation-guide)
- [Demo](#demo)
- [Instructions for use](#instructions-for-use)
- [Reproducing the paper](#reproducing-the-paper)
- [Tests](#tests)
- [License](#license)
- [Citation](#citation)
- [Issues](https://github.com/kiharalab/CryoPilot/issues)

# Overview

CryoPilot has two agents.

The **reconstruction agent** processes a single-particle dataset in CryoSPARC. Starting from movies, micrographs, or a particle stack, it runs motion correction, CTF estimation, particle picking, 2D classification, ab initio reconstruction, heterogeneity analysis, and refinement. After each job it examines the results, such as class averages, maps, and FSC curves, and chooses the next job. Every job is an ordinary CryoSPARC job, so you can follow a run in the CryoSPARC interface and continue it by hand.

The **modeling agent** builds an atomic model from a reconstructed map. You give it the map, its resolution, and the sequences and copy numbers of the assembly. It selects the contour level, checks the map hand, builds the model with CryoZeta, scores the density support of each residue with DAQ, removes unsupported residues, and refines the model with Phenix and Rosetta. Like the reconstruction agent, it works in a persistent Python environment, where the modeling steps are Python functions, and it can give a sub-task to a sub-agent. It follows a modeling guide of ten standard stages, and it works step by step with you or runs on its own when you ask.

You can use both agents from a local web application or from the terminal.

> **Where to install CryoPilot.** The reconstruction agent reads and writes CryoSPARC project files directly, so CryoPilot must be installed on the Linux machine where CryoSPARC is installed, with access to the same file system. On a Mac, you can install CryoPilot to use the modeling agent locally, but the reconstruction agent will not work there.

# Repository contents

[kiharalab/CryoPilot](https://github.com/kiharalab/CryoPilot) is the canonical repository for both agents, the web application, and release tooling. Develop, test, and build releases from the same checkout.

| Path | What it holds |
| --- | --- |
| [`reconstruction_agent/agent_engine.py`](./reconstruction_agent/agent_engine.py) | The single model and tool loop for both agents and their recursive calls. It reserves child turns, retries context overflow, commits each tool result with its attachments, and records the outcome. |
| [`reconstruction_agent/harness.py`](./reconstruction_agent/harness.py) | Reconstruction tools, CryoSPARC workspace binding, session recovery, and the command-line entry point. |
| [`modeling_agent/modeling_harness.py`](./modeling_agent/modeling_harness.py) | Modeling tools, the persistent Python workspace, cancellation, and progress events. |
| [`reconstruction_agent/agent_context.py`](./reconstruction_agent/agent_context.py) | Both agents select messages and saved IDs together and validate summaries against their own schemas. |
| [`reconstruction_agent/agent_transcript.py`](./reconstruction_agent/agent_transcript.py) | Redaction, tool definitions, image attachments, and recovery of unfinished calls. |
| [`reconstruction_agent/cryosparc_repl.py`](./reconstruction_agent/cryosparc_repl.py) | The persistent Python session and CryoSPARC helper functions that the reconstruction agent works in. |
| [`reconstruction_agent/llm_client.py`](./reconstruction_agent/llm_client.py) | The model clients both agents use for OpenAI, Anthropic, Gemini, and Ollama. |
| [`reconstruction_agent/session_store.py`](./reconstruction_agent/session_store.py) | SQLite storage for both agents' transcripts, checkpoints, and sub-agent traces. |
| [`reconstruction_agent/startup_cli.py`](./reconstruction_agent/startup_cli.py) | Terminal prompts that collect the dataset description for a new reconstruction session. |
| [`reconstruction_agent/guides/`](./reconstruction_agent/guides) | The cryo-EM processing guides that the reconstruction agent searches: the general guide and the experimental self-evolution summary. |
| [`reconstruction_agent/tests/`](./reconstruction_agent/tests) | Unit tests for the reconstruction agent. |
| [`modeling_agent/`](./modeling_agent) | The modeling agent, its modeling functions and guide, the vendored DAQ model, and its tests. |
| [`app/`](./app) | The local web application (FastAPI server and React frontend) for both agents. |
| [`setup.sh`](./setup.sh) | Creates the Python environments, builds the web frontend, and checks the external programs. |
| [`packaging/`](./packaging) | [Linux build instructions](./app/README.md#compiled-executable), pinned build dependencies, launcher, and release manifest generator. |

# System requirements

## Hardware requirements

The reconstruction agent must run on the machine where **CryoSPARC** is installed, because it reads and writes the CryoSPARC project files directly. That machine needs the NVIDIA GPUs and storage that CryoSPARC requires for the dataset. CryoPilot itself adds little load: the agents send requests to the OpenAI, Anthropic, or Gemini API, and the modeling agent runs DAQ, fitting, and refinement on the CPU.

The modeling agent alone runs on any standard computer with an internet connection, including a Mac. It does not need a GPU.

## Software requirements

### Operating systems

The compiled binary runs on Linux x86_64 with glibc 2.28 or newer (RHEL, Rocky, or Alma 8+, Ubuntu 20.04+, Debian 10+). From source, both agents run on Linux, and the modeling agent also runs on macOS.

CryoPilot has been tested on:

- Linux (both agents): Ubuntu 26.04.1 LTS (kernel 7.0, glibc 2.43), 48 CPU cores, 247 GB RAM, with CryoSPARC v5.0.2 and later v5.1.2 installed on the same machine and two NVIDIA RTX PRO 6000 Blackwell GPUs.
- macOS (modeling agent): 26.6.2 on Apple M3 Max (arm64), 64 GB RAM.

### Accounts and services

- An API key from **OpenAI** (`OPENAI_API_KEY`), **Anthropic** (`ANTHROPIC_API_KEY`), or **Google** (`GEMINI_API_KEY`, for Gemini 4 models). On OpenAI, both agents use GPT-5.5 by default, at the `xhigh` reasoning setting for the reconstruction agent and `high` for the modeling agent, as in the paper. On Anthropic, the web application starts both agents on `claude-sonnet-5-5`, and on Google on `gemini-4-neon`. You can choose any other model from these providers (see [Instructions for use](#instructions-for-use)).
- A **CryoSPARC v5.0.x or v5.1.x** instance and user account, for the reconstruction agent. For an installation from source, install the cryosparc-tools release with the same minor version as your CryoSPARC (5.0 or 5.1). The packaged program has cryosparc-tools 5.0.2, which works with both.
- A **CryoZeta** account on the Kihara Lab EM server (<https://em.kiharalab.org>), for model building by the modeling agent. Alternatively, a [CryoZeta](https://github.com/kiharalab/CryoZeta) installation with an NVIDIA GPU of 32 GB or more, on the same computer or on another one that CryoPilot reaches over SSH with a key; choose it in **Settings > Modeling**, where **Setup guide** walks through installing CryoZeta and setting up the SSH key. Its MSAs come from a ColabFold MMseqs2 server.

### Python dependencies

The reconstruction agent and web server use Python 3.11 (tested 3.11.9 and 3.11.15):

```
openai>=2.0.0           # tested 2.43.0
anthropic>=2.3          # tested 2.3.0
pillow>=11
cryosparc-tools>=5.0,<5.2   # the minor version of your CryoSPARC; tested 5.0.2, 5.0.3, and 5.1.0
matplotlib>=3.8.0
mrcfile>=1.5.0
numpy>=1.26.0
fastapi>=0.104          # web application only
uvicorn>=0.24           # web application only
python-multipart>=0.0.6 # web application only
websockets>=12          # web application only (terminal)
requests>=2.32          # web application only (CryoZeta sign-in)
```

The modeling agent uses Python 3.10 or newer (tested 3.11 and 3.13) and pins its dependencies in [`modeling_agent/uv.lock`](./modeling_agent/uv.lock). Its main dependencies are `openai`, `anthropic`, `httpx`, `numpy`, `scipy`, `gemmi`, `mrcfile`, `onnxruntime`, `matplotlib`, and `requests`.

### External programs for the modeling agent

| Program | Tested version | Used for |
| --- | --- | --- |
| [PyMOL](https://pymol.org) | 3.1.8 | Map-model overlay images |
| [UCSF ChimeraX](https://www.cgl.ucsf.edu/chimerax/) with the QScore bundle | 1.12 | Simulated density and Q-scores |
| [Phenix](https://phenix-online.org) | 2.2 | Real-space refinement, map-model correlation, and MolProbity validation |
| [Rosetta](https://rosettacommons.org/software/) | 3.13 | Density-guided refinement |
| [ripgrep](https://github.com/BurntSushi/ripgrep) | any | File search by the agent |

Building the web frontend from source needs Node.js 20.19 or newer (tested 23.6.1).

VESPER, which fits models into maps, is built into the compiled CryoPilot program and needs no separate installation. It uses an NVIDIA GPU (RTX 20 series or newer, with a driver for CUDA 13) and the CPU otherwise. Source installs do not include VESPER; the modeling agent then works without the fitting tool.

# Installation guide

## Option 1: compiled binary (Linux)

On the CryoSPARC machine, run:

```bash
curl -fsSL https://cryopilot.vercel.app/install.sh | sh
```

The installer asks where to keep the program (`~/.local/share/cryopilot/` by default), where to put the `cryopilot` command (`~/.local/bin`), where the first start unpacks it (`~/.cache/cryopilot/`), and whether to add the command's folder to your PATH. Press Enter to keep each default. It then downloads the binary from kiharalab.org and checks its SHA-256. To install with the defaults and no questions, run `curl -fsSL https://cryopilot.vercel.app/install.sh | sh -s -- --yes`. Open a new terminal and start it with `cryopilot`. You can also download `cryopilot-<version>-linux-x86_64` from <https://cryopilot.vercel.app>, then run `chmod +x` on it and start it directly.

The binary is one file that contains both agents, the web application, the DAQ model, VESPER with the NVIDIA CUDA libraries it uses, and ripgrep. It does not need Python or Node.js. Install PyMOL, ChimeraX with the QScore bundle, Phenix, and Rosetta separately for modeling. The first start unpacks the program (about 1.3 GB) into `~/.cache/cryopilot/`, which takes 10 to 30 seconds; later starts begin at once. Set `CRYOPILOT_CACHE` to unpack it elsewhere.

Run `cryopilot reconstruct --help` or `cryopilot model --help` to use either agent directly in the terminal. The packaged modeling command keeps its files in `~/.cryopilot/modeling/` unless you set `MODELING_AGENT_SANDBOX`. Both commands support `--session-db` and `--resume`.

## Option 2: from source

Install [uv](https://docs.astral.sh/uv/) if you do not have it (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then:

```bash
git clone https://github.com/kiharalab/CryoPilot.git
cd CryoPilot
./setup.sh
```

`setup.sh` does the following:

1. Creates `.venv/` with Python 3.11 for the reconstruction agent and the web server. uv downloads Python 3.11 if it is not installed.
2. Creates `modeling_agent/.venv/` for the modeling agent from the pinned versions in `modeling_agent/uv.lock`.
3. Builds the web frontend if Node.js 20.19 or newer is installed.
4. Reports which of PyMOL, ChimeraX, Phenix, Rosetta, and ripgrep it can find, and how to point CryoPilot to any that are missing.

You can run `./setup.sh` again at any time to update the environments. Use `--skip-frontend` to leave out the frontend. PyMOL, ChimeraX, Phenix, and Rosetta are installed by their own instructions. In ChimeraX, install the Q-score bundle once with `toolshed install QScore`.

`setup.sh` took about 3 minutes on the Linux machine above and less than 1 minute on the Mac.

If you prefer conda, `environment.yml` creates the reconstruction environment instead of step 1 (`conda env create -f environment.yml`, then `pip install -r app/requirements.txt`).

# Demo

## Modeling demo: validate a deposited model

This demo runs the modeling agent on a public map and model pair, EMDB [EMD-29700](https://www.ebi.ac.uk/emdb/EMD-29700) (2.2 Å) with its fitted model PDB [8G3K](https://www.rcsb.org/structure/8G3K). It needs an OpenAI API key, PyMOL, ChimeraX with the QScore bundle, and Phenix, but not CryoSPARC or CryoZeta.

```bash
cd modeling_agent
mkdir -p data
curl -L https://files.wwpdb.org/pub/emdb/structures/EMD-29700/map/emd_29700.map.gz | gunzip > data/emd_29700.map
curl -L -o data/8g3k.pdb https://files.rcsb.org/download/8G3K.pdb
curl -L -o data/8g3k.fasta https://www.rcsb.org/fasta/entry/8G3K

export OPENAI_API_KEY=sk-...
uv run python modeller.py "validate the model data/8g3k.pdb with map data/emd_29700.map at contour 0.56 and resolution 2.2 angstroms"
```

**Expected output.** The terminal prints each step of the agent as it finishes (its reasoning, the Python code it runs, and the modeling functions that code calls, with their results), and ends with a written assessment of how well the model fits the map. Unless the agent names another folder, each modeling function writes its files to its own folder under `modeling_agent/outputs/`, for example:

- `validation/data_8g3k__emd_29700/`: map-model correlation (phenix.map_correlations) and MolProbity results
- `daq/data_8g3k__emd_29700/`: per-residue DAQ scores as CSV, with profile plots
- `support/data_8g3k__emd_29700.csv`: per-residue density support at the given contour
- `contour_views/` and `overlays/`: PNG images of the map and of the model in the density

The assessment should report the global fit and geometry of 8G3K with the Phenix numbers, and list the loop and terminal segments with weaker density support. The exact wording and the set of flagged segments can differ between runs.

**Expected run time.** Most of the run time is spent on model requests, DAQ, and Phenix validation. The demo does not use a GPU, so a desktop computer with a broadband connection runs it at about the speed of the Linux machine described in [System requirements](#system-requirements).

## Reconstruction demo: EMPIAR-10025 tutorial subset

This demo runs the reconstruction agent on the 20-movie subset of EMPIAR-10025 (*Thermoplasma acidophilum* 20S proteasome) that CryoSPARC provides as its introductory tutorial dataset (about 8 GB). Run all of it on the CryoSPARC machine. First, in a folder that the CryoSPARC user can read:

```bash
cryosparcm downloadtest
tar xvf empiar_10025_subset_v1.tar           # CryoSPARC v4: empiar_10025_subset.tar
```

Then, from the CryoPilot folder:

```bash
source .venv/bin/activate
export OPENAI_API_KEY=sk-...
python reconstruction_agent/harness.py
```

Answer the prompts as follows:

| Prompt | Answer |
| --- | --- |
| Dataset kind | `movies` |
| Dataset path | `<download folder>/*.tif` |
| Pixel size | 0.6575 Å |
| Accelerating voltage | 300 kV |
| Spherical aberration | 2.7 mm |
| Total exposure dose | 53 e⁻/Å² |
| Gain reference | `<download folder>/norm-amibox05-0.mrc` |
| Expected particle diameter | 150 Å |
| Scientific objective | for example, "a high-resolution consensus map" |

Give your CryoSPARC login, a project title, and a parent directory for the new project as well.

**Expected output.** A new CryoSPARC project titled as you entered, with a workspace named "Automated Reconstruction" that holds every job the agent created, and a final refined and sharpened map with its FSC curve. The agent ends the run with a written processing report.

**Expected run time.** The reconstruction runs in the paper took 2–148 h from the first to the last agent step (median 29 h). The run time depends on the size of the dataset, the number of jobs the agent decides to run, and the speed of the CryoSPARC GPUs.

# Instructions for use

From source, activate the environment that `setup.sh` created before you run the commands below:

```bash
source .venv/bin/activate
```

## Web application

Start the server from the binary (`cryopilot`) or from source (`python app/serve.py`). It listens on `127.0.0.1:8790`, prints an access link such as `http://127.0.0.1:8790/?token=...`, and opens it in your browser. The token keeps other users of a shared computer out of your sessions. A new token is made each time the server starts, so you open the new link after a restart. Set `CRYOPILOT_TOKEN` (at least 22 characters) to keep the same link.

The first time, CryoPilot asks you to agree to its license, then asks for an OpenAI, Anthropic, or Gemini API key, your CryoSPARC URL, email, and password, and your CryoZeta account, and which processing guide the reconstruction agent follows. It also shows which modeling programs it found. Passwords stay in the server's memory unless you choose to remember them on this computer.

The window has three columns, and you can drag each divider:

- On the left, your projects and their sessions.
- In the middle, the conversation with an agent. You start a run, follow it, and steer it from the message box, and you can stop it at any time.
- On the right, a workbench. It has a Mol* viewer, the maps from the CryoSPARC jobs of a reconstruction session, the residue-wise DAQ profile of a model, a sequence view and an alignment (MSA) view that are linked to the model in the viewer, and the project files. A terminal on the CryoSPARC computer sits underneath. The modeling agent can show files in these panels and read what they show, and a file link in the chat opens the file in its panel.

A reconstruction session starts from the dataset paths, the acquisition parameters, and your goal. A modeling session starts from a request in your own words. You can attach maps that your reconstruction sessions produced, or files from your computer. In **Settings** you can switch between the two processing guides (the general guide and the CryoSPARC v5 guide), change the default models, and sign in to each service again.

The message box shows what each session has cost so far, estimated from the providers' list prices. **Settings → Spending** sets a limit for new sessions: a session that reaches it pauses before its next model request, and keeps all its work until you raise the limit. **Settings → Alerts** sends a message to a Slack-style webhook or by email when a run finishes, asks a question, fails, or pauses; nothing is sent until you add a destination, and the agent's own words go along only if you turn that on. **Run report and transcript**, in a session's menu, shows the final map or model with its FSC or validation numbers, the jobs and parameters that led to it, the software versions, the cost, and a draft Methods paragraph, and downloads the report and the whole conversation.

Because CryoPilot runs on the CryoSPARC machine, you will usually open it from your own computer. Forward the port over SSH, then open the printed link:

```bash
ssh -L 8790:127.0.0.1:8790 you@workstation
```

Options: `--port N`, `--no-open`, and `--no-auth` (only on a computer that no one else can log in to, and only with the default `--host`). From source, `--rebuild` rebuilds the frontend and `--dev` reloads the server when its code changes. See [`app/README.md`](./app/README.md) for details.

### Run it for your lab

CryoPilot can also run in the background like CryoSPARC, so people on your network open it by the computer's name and sign in with one shared password. Run these commands on the CryoSPARC computer, as the user who should own the projects:

```bash
cryopilot password        # choose the password everyone signs in with
cryopilot start --lan     # start in the background on port 8790
```

`start` prints the links to share, for example `http://workstation:8790`. The server keeps running after you log out, until you stop it or the computer shuts down. Everyone who signs in shares the same projects, settings, and accounts (the OpenAI key and the CryoSPARC login), and can use the terminal, which runs as your user. So give the password only to people you trust with that account.

| Command | Effect |
| --- | --- |
| `cryopilot start [--lan] [--port N]` | Start in the background. Without `--lan`, it answers only on this computer (use `ssh -L`). The address is saved for later starts. |
| `cryopilot stop` | Stop it. Agent runs in progress stop too. |
| `cryopilot restart` | Stop and start again with the same address. Run it after you change the password. |
| `cryopilot update` | Show what changed in a newer version and install it. `--check` only shows what changed. |
| `cryopilot status` | Show whether it runs and the links to open. |
| `cryopilot log [-f]` | Show the server log (`~/.cryopilot/app/server.log`). |
| `cryopilot password` | Set or change the password. A new password signs every browser out. |

From source, use `python app/serve.py start --lan` and so on. The connection is plain HTTP, as in a default CryoSPARC installation, so use it only on a network you trust, or put an HTTPS proxy in front. To start CryoPilot when the computer boots, ask your administrator to run `cryopilot start --lan` from a systemd service or `@reboot` cron job for your user.

## Reconstruction agent from the terminal

```bash
python reconstruction_agent/harness.py                          # start a new session; prompts for the dataset
python reconstruction_agent/harness.py --resume SESSION_ID      # resume a stopped session
python reconstruction_agent/harness.py --from-project P12       # continue an existing CryoSPARC project
```

The prompts ask for your CryoSPARC login, a project title and parent directory, the dataset kind (`movies`, `micrographs`, or `particles`), server-visible paths, pixel size, accelerating voltage, spherical aberration, total exposure dose, an optional gain reference and defect file, an optional sample description, the expected particle diameter, an optional molecular mass, and a scientific objective in your own words.

With `--from-project`, the session continues a CryoSPARC project that you or an earlier session started, for example after a failed run or after processing by hand. It asks only for the sample and the objective. The agent works in a new workspace of its own in that project: it first surveys every job in the project, then continues from the best results there, and it cannot queue, change or delete jobs in other workspaces. When the session database holds earlier sessions for the project, the agent also reads their last notes. Useful options:

| Option | Default | Effect |
| --- | --- | --- |
| `--from-project PROJECT_UID` | none | Continue an existing CryoSPARC project in a new workspace instead of importing a dataset. |
| `--processing-guide original\|experimental\|PATH` | `original` | Processing guide the agent searches: `original` is the general guide, `experimental` the self-evolution summary. |
| `--model` | `gpt-5.5` | Model for a new session (also `OPENAI_MODEL`). A Claude model such as `claude-sonnet-5-5` runs on the Anthropic API and needs `ANTHROPIC_API_KEY`; a Gemini model such as `gemini-4-neon` runs on the Gemini API and needs `GEMINI_API_KEY`. |
| `--reasoning-effort` | `xhigh` | Reasoning setting for a new session (also `REASONING_EFFORT`). For Claude models it sets the effort level, and for Gemini models the thinking level; `none` and `minimal` become `low`. |
| `--cryosparc-url`, `--cryosparc-email` | prompted | CryoSPARC login. The password is prompted or read from `CRYOSPARC_PASSWORD`. |
| `--session-db` | `~/.cryopilot/sessions.sqlite3` | Session database (also `CRYOPILOT_SESSION_DB`). |

Press Ctrl-C to stop a turn. The session is saved at a checkpoint and can be resumed with `--resume`.

## Modeling agent from the terminal

```bash
cd modeling_agent
export CRYOZETA_USERNAME=you@example.edu
read -s CRYOZETA_PASSWORD; export CRYOZETA_PASSWORD
uv run python modeller.py "Build the most accurate atomic model supported by data/map.mrc at 3.1 Å resolution. The assembly is two copies of data/seq.fasta."
```

Place input files under `modeling_agent/` (for example in `data/`), because the modeling functions only read and write inside its own folder. CryoZeta jobs can take hours; the agent waits for them and checks every 30 minutes. The full modeling runs in the paper took 2.6–10.8 h, most of it spent waiting for CryoZeta. If PyMOL, ChimeraX, Phenix, or Rosetta are not on `PATH`, set `PYMOL_EXECUTABLE`, `CHIMERAX_EXECUTABLE`, `PHENIX_BIN`, or `ROSETTA_BIN` and `ROSETTA3_DB`. `MODELING_MODEL` (default `gpt-5.5`; a Claude model needs `ANTHROPIC_API_KEY` and a Gemini model `GEMINI_API_KEY`), `MODELING_REASONING_EFFORT` (default `high`), and `MODELING_MAX_TURNS` (default 500) control the agent loop. `--resume SESSION_ID` continues an earlier session. See [`modeling_agent/README.md`](./modeling_agent/README.md) for each function.

## Where CryoPilot keeps its data

| What | Location |
| --- | --- |
| Reconstruction sessions | `~/.cryopilot/sessions.sqlite3` |
| Web application projects, sessions, uploads, and map previews | `~/.cryopilot/app/` (`CRYOPILOT_APP_HOME`) |
| Modeling workspaces | `modeling_agent/workspaces/` from source, `~/.cryopilot/app/modeling/` in the binary |
| CryoSPARC jobs | The CryoSPARC project you named at startup |

Credentials come from the environment or from the web application. The web application keeps passwords in memory, unless you turn on "Remember passwords on this computer". It then stores them in `~/.cryopilot/app/credentials.json`, which only your user account can read.

# Reproducing the paper

1. Download the datasets from EMPIAR under the accession codes in Extended Data Table 1 of the paper.
2. Download the data package from <https://kiharalab.org/CryoPilot/cryopilot_data.tar.gz>. For each reconstruction run it holds the reported maps, the CryoSPARC job records, and the complete agent session; for each modeling run it holds the inputs and every file the agent wrote. `index.md` inside the package describes the layout.
3. Run each reconstruction with `python reconstruction_agent/harness.py` and the dataset parameters recorded in that run's `session.json` in the package. Run each modeling job with the map, resolution, and sequences in its `inputs/` folder. The default model and reasoning settings are the ones used in the paper.

Language-model outputs are not deterministic, so a new run takes its own processing route. The session records in the data package let you check each decision in the reported runs.

# Tests

```bash
python -m pytest reconstruction_agent/tests                  # reconstruction agent (needs pytest)
python -m pytest app/tests                                   # web application (needs pytest and httpx)
cd modeling_agent && uv run --with pytest python -m pytest tests   # modeling agent
```

The tests run offline and do not need CryoSPARC, CryoZeta, or an API key.

# License

CryoPilot is free for noncommercial use under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0). See [`LICENSE`](./LICENSE). Noncommercial use includes academic research, teaching, and personal study. Universities, research institutes, and government labs may use CryoPilot whatever their source of funding. The app asks you to accept the license the first time it opens.

For commercial use, contact Daisuke Kihara (dkihara@purdue.edu). The commercial license agreement is in [`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md).

Versions 0.1.3 and earlier were released under the GNU General Public License v3.0, and copies of those versions stay under it.

CryoPilot includes the DAQ model and scoring code from [DAQ](https://github.com/kiharalab/DAQ), which is licensed with CryoPilot under the same terms ([`modeling_agent/vendor/daqcore/LICENSE`](./modeling_agent/vendor/daqcore/LICENSE)). The compiled binary also includes VESPER from the Kihara lab and the NVIDIA CUDA runtime, cuFFT, and NVRTC libraries under the NVIDIA software license. CryoSPARC, CryoZeta, PyMOL, ChimeraX, Phenix, and Rosetta are separate programs with their own licenses and are not distributed here.

# Citation

If you use CryoPilot, please cite:

> Punuru, P., Klose, T. & Kihara, D. Agentic cryo-EM structure determination with CryoPilot. (in submission)

For questions, open an [issue](https://github.com/kiharalab/CryoPilot/issues) or contact Daisuke Kihara (dkihara@purdue.edu).
