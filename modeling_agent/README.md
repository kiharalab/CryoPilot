# Cryo-EM Modeling Agent

A cryo-EM modeling agent for building, fitting, refining, and validating
atomic models in cryo-EM maps. It is a recursive language model, like the
reconstruction agent. The model has two tools: `run_code`, which runs Python in
one persistent namespace, and `view_image`. The modeling functions are plain
Python functions in that namespace: they take file paths, write their outputs
to files, and return a result that prints as a short summary. `tools()` lists
them and `help(name)` documents one. It uses `gpt-5.5` by default, a Claude
model such as `claude-sonnet-5-5` with `ANTHROPIC_API_KEY`, or a Gemini model
such as `gemini-4-neon` with `GEMINI_API_KEY`. All three go through the
reconstruction agent's `llm_client.py`, and sessions are kept with its
`session_store.py`.

The modeling functions, by group:

- Shell and images: `sh`, `view`
- Maps: `map_info`, `flip_map`, `render_map_views`
- Building: `submit_cryozeta`, `check_cryozeta_job`, `wait_for_cryozeta`,
  `download_cryozeta_result`
- Fitting: `search_pdb_homologs`, `download_pdb_homolog`, `align_model_to_map`,
  `compare_map_hands`
- Scoring: `run_daq`, `run_qscore`, `residue_support`, `validate_model_phenix`,
  `compare_daq_stages`
- Changing a model: `find_regions`, `trim_regions`, `edit_model`,
  `refine_phenix`, `refine_rosetta`
- Looking: `render_map_model`, `render_pdb`

`guide_search(term)` and `guide_section(name)` search and open the modeling
guide, `guides/modeling-guide.md`. Part 1 is a standard pipeline of ten stages,
from checking the inputs to the final validation, with the function to call at
each stage. Part 2 holds expert notes on contour, candidates, what to remove,
refinement, and judging a model. For a request to build a model, the agent
follows the pipeline by default and reads each stage before it starts it.

`run_daq` resamples maps to 1 Å in physical coordinates before inference and
writes separate `candidate_NNN/` artifacts for each model alternative. CSV and
summary AA, Cα, SS, and supplementary combined scores are raw; optional smoothing
is separately labeled. Profiles have one row per chain and separate AA/CA/SS
panels against residue numbers, retaining insertion codes. Unscored residues
remain missing and have zero occupancy in annotated PDB/mmCIF files. SS uses a
Cα-distance heuristic, not DSSP. The grid reference is the average prediction
over sampled map points above the contour, so this bridge is not numerically
identical to original DAQ model-position normalization.

`search_pdb_homologs` searches **experimental PDB only** for each unique
supplied protein sequence. The search records assembly copy counts,
sequence identities, aligned coverage, and query/subject alignments. It downloads
one resolved polymer copy per selected reference, rather than the whole PDB
entry. No AFDB search or ESMFold2 prediction is used.

`flip_map` writes a map-only reflection and records its physical transform;
original inputs and protein chirality are preserved. `align_model_to_map` uses
VESPER for rigid-body alignment, with its original method and DOT score. VESPER
is built into the compiled CryoPilot program, and each fit runs in a process of
its own (`vesper_fit.py`). ChimeraX `molmap` simulates the selected model's
density; VESPER searches its placement in a canonicalized, 1 Å experimental
map, and its physical rotation/translation is applied to the atomic coordinates.
The function retains alternative placements, fitted mmCIFs, the settings, and the
VESPER version and compute backend. Reflections and nonrigid atomic
transforms are rejected.

`run_qscore` uses the ChimeraX QScore bundle with fixed sampling settings and
saves raw per-atom scores, including missing coverage, for judging local fit.
QScore uses the ChimeraX implementation, which differs slightly from the original
MapQ sampling algorithm.

`render_map_model` uses headless PyMOL to return three density-overlay views,
with optional residue selections for local inspection. Whole-model views show
the full density; focused views carve density around the selected atoms.
`render_pdb` renders the model alone, which is not evidence of map fit. DAQ
coloring is red low / white zero / blue high, with unscored residues gray.
Functions that draw show their PNGs to the agent, and `view(path)` shows any
other image.
On module-based clusters such as Zebra, the default `/usr/local/bin/pymol`
starts interactive Bash and can suspend background agents. The functions resolve
the module-provided noninteractive executable instead; `PYMOL_EXECUTABLE` may
also specify that executable explicitly.

`map_info` reads a map's header and value statistics and computes the
surface-area curve over contour levels, with a suggested contour at its first
knee. `residue_support` and `run_daq` write per-residue tables. `find_regions`
lists the runs of residues in any such table that meet a condition, for example
`"fraction_above_contour < 0.5"`, and writes nothing. `trim_regions` removes
exactly the regions it is given and writes a new file with a `.trim.json`
record beside it. There is no fixed threshold: the agent decides what to remove
from the evidence, or asks the user, and records why.

The agent's instructions (`prompts.py`) make it a general modeling agent. It
does what a request asks at the size it asks: a single question gets a direct
answer, and a request to build a model is carried through. When the user works
with it step by step, it shows the evidence and asks before expensive or
hard-to-undo choices; when asked to run on its own, it decides, records why in
`decision_log.md`, and continues. Agent code can call `rlm(task)` to give one
bounded task to a sub-agent with a fresh context and the same variables and
files, for example to assess one candidate or to review the final model. The
limits are a depth of 3 and 24 sub-agent calls per user message
(`MODELING_RLM_MAX_DEPTH`, `MODELING_RLM_MAX_CALLS`). A turn may make up to 500
model requests (`MODELING_MAX_TURNS`). The functions compute searches,
transforms, and scores deterministically.

`modeling_harness.py` runs the loop, and `modeling_env.py` builds the namespace
and reports every function call as a step nested under the code step that made
it. The transcript, checkpoints, and sub-agent traces are kept in SQLite, so a
session can be resumed; the Python variables of the earlier process are gone
after a resume.

`sh` runs a shell command with `/bin/bash` in the workspace and returns stdout,
stderr, and the exit code. It runs in a process group of its own that Stop
ends, with an environment that has no credentials. The harness moves API keys
and passwords out of the process environment before agent code runs.

The CryoZeta functions authenticate with the Kihara Lab EM server, submit a map
plus protein/DNA/RNA FASTA inputs, check job state, and download a completed
mmCIF model. Credentials are read by deterministic client code and are never
accepted as function arguments.

With `CRYOZETA_MODE=local`, the same four functions run CryoZeta on this computer
instead (`cryozeta_local.py`). A submission copies the map into a job folder,
`cryozeta_jobs/local-<date>-<time>-<id>/`, and starts a runner in the
background. The runner gets the MSAs from a ColabFold MMseqs2 server, writes
CryoZeta's input JSON, waits for a free GPU from the allowed ones, and runs the
installation's `inference_demo.sh` (`large_inference_demo.sh` above 2,800
residues). It then writes the candidates as the models of one mmCIF, like the
EM server's `CryoZeta_model_all.cif`. The MSA files are split the way
CryoZeta's own example MSAs are: `uniref100_hits.a3m` holds ColabFold's UniRef
hits and `mmseqs_other_hits.a3m` its environmental hits. RNA chains get only
their own sequence, as ColabFold has no RNA search. MSAs are cached by sequence.
A lock file per GPU and computer keeps two jobs off one GPU, and the CryoZeta
check refuses a pixi older than 0.84.2 and pixi environments built for another
kind of computer. A local job keeps running when the session stops;
`job.json`, `runner.log`, and `cryozeta.log` in its folder show its state.
The GPU locks are in `~/.cryopilot/cryozeta_gpu_locks` (`CRYOZETA_GPU_LOCKS`),
so every session on a computer, and every job sent to it over SSH, waits for the
same GPUs.

With `CRYOZETA_MODE=remote`, the functions run CryoZeta on another computer over
SSH instead (`cryozeta_remote.py`). Any computer works that this one reaches
with `ssh` and a key, and that has CryoZeta, an NVIDIA GPU, and Python 3.9 or
newer; nothing is installed there. `cryozeta_local.py` needs only Python's
standard library, so it is the runner on the other computer too: each call
sends it over the SSH connection. A submission sends the job (its settings and
the map) as one tar stream into the work folder there, and starts the runner in
the background, which does what a local job does. Status checks run the runner
there to read the job's state. When the job is done, only the candidates and
the logs come back, and they are merged here. Job IDs start with `remote-`, and
the record in `cryozeta_jobs/remote-.../remote.json` keeps the host, the work
folder, the Python command and the setup command, so a job keeps going to the
computer it started on. `ssh` runs with `BatchMode=yes`: no password prompts,
no unknown host keys accepted. A host that does not answer gives the status
`Unreachable`, not a failure, and the next check tries again.

The terminal prints each step when it finishes, with the steps that a code
step or a sub-agent ran indented beneath it:

- model-provided reasoning summaries under `[reasoning]`
- the code of each step under `[run_code]`, and each modeling function it called
  under the function's name
- bounded results under `[result …]`, or `[failed …]` for a step that failed
- sub-agent tasks under `[sub-agent]`
- the final response under `[answer]`

Reasoning summaries explain the agent's approach without exposing private
hidden chain-of-thought. Image payloads are shown as a count of images rather
than base64 data.

## Install

From this directory:

```bash
uv sync
```

Install PyMOL and ChimeraX (macOS application bundles are detected). In ChimeraX,
install its Q-score extension once:

```text
toolshed install QScore
```

The headless bridge stages its Python script and `config.json` together and runs
`chimerax --nogui --exit --script chimerax_support.py` from that directory.
Configuration and workspace paths are passed through JSON, not the launcher's
command line. On module-based clusters such as Zebra, the default
`/usr/local/bin/chimerax` launches interactive Bash and can stop parallel tools
with `SIGTTIN`. The bridge resolves the noninteractive binary with
`module load chimerax` or accepts its path in `CHIMERAX_EXECUTABLE`.

VESPER comes with the compiled CryoPilot program, with the NVIDIA CUDA libraries
it uses; a source install does not include it, and the agent then works without
`align_model_to_map`. VESPER picks a backend itself: CUDA on an NVIDIA GPU (RTX 20
series or newer, driver for CUDA 13), and CPU threads otherwise. Set
`VESPER_BACKEND` (`cuda`, `vulkan`, or `cpu`) to choose one, and
`CUDA_VISIBLE_DEVICES` to choose the GPU on a shared machine.

The process reads `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`
from the environment, as the model needs. It does not copy or write the key.

To use CryoZeta, also provide the EM-server account through environment
variables. Keep these values out of prompts and repository files:

```bash
export CRYOZETA_USERNAME="your-email@example.edu"
read -s CRYOZETA_PASSWORD
export CRYOZETA_PASSWORD
```

`CRYOZETA_BASE_URL` is optional and defaults to
`https://em.kiharalab.org`.

To run CryoZeta on this computer instead, point the agent at a CryoZeta checkout
after its setup (`pixi run setup`, which also downloads the weights):

```bash
export CRYOZETA_MODE=local
export CRYOZETA_LOCAL_PATH=/path/to/CryoZeta
export CRYOZETA_LOCAL_GPUS=1,2            # optional; empty means any GPU
export CRYOZETA_MSA_SERVER=https://api.colabfold.com   # optional
```

A job waits for a GPU with about 30 GB free (`CRYOZETA_LOCAL_MIN_FREE_MB`).
The protein sequences go to the MSA server.

To run it on another computer over SSH, with CryoZeta set up there:

```bash
export CRYOZETA_MODE=remote
export CRYOZETA_REMOTE_HOST=me@gpu-server     # anything ssh accepts; key login only
export CRYOZETA_REMOTE_PATH=~/CryoZeta         # the checkout on that computer
export CRYOZETA_REMOTE_GPUS=0                  # optional; empty means any GPU there
export CRYOZETA_REMOTE_WORKDIR=~/.cryopilot/cryozeta_remote   # optional
export CRYOZETA_REMOTE_PYTHON=python3          # optional; Python 3.9+ there
export CRYOZETA_REMOTE_SETUP='source ~/cryozeta-env.sh'   # optional; runs there first
```

## Run

```bash
uv run python modeller.py "validate the model data/8g3k.pdb with map data/emd_29700.map please and make a nice plot and visualization"
```

To submit the bundled public example to CryoZeta:

```bash
uv run python modeller.py "submit a CryoZeta structure-modeling job using map data/emd_29700.map, protein FASTA data/8g3k.fasta, contour 0.56, and resolution 2.2 angstroms"
```

CryoZeta jobs can take hours. After submission, the agent calls
`wait_for_cryozeta`, which checks immediately and then every 30 minutes (every 5
minutes for a local job) without a deadline until the job succeeds. A terminal failure ends the wait
with an error. Ctrl-C stops the current turn without cancelling the remote job.

Without a request, `modeller.py` prompts for one; `-i` keeps prompting after
the first request. Other options:

| Option | Default | Effect |
| --- | --- | --- |
| `--model` | `gpt-5.5` (`MODELING_MODEL`) | Model for a new session |
| `--effort` | `high` (`MODELING_REASONING_EFFORT`) | Reasoning effort |
| `--workspace` | `.` | Project workspace, relative to `modeling_agent/` or absolute |
| `--resume SESSION_ID` | none | Continue an earlier session |
| `--session-db` | `workspaces/modeller_sessions.sqlite3` | Database of the terminal sessions |

After `uv sync`, this equivalent command also works while the virtual
environment is active:

```bash
python modeller.py "validate the model data/8g3k.pdb with map data/emd_29700.map please and make a nice plot and visualization"
```

The bundled example pair is EMDB EMD-29700 with its fitted PDB model 8G3K.
The depositor-recommended contour is `0.56`; include it in a request if you want
the agent to pass that exact value to DAQ.

## Tests

Run the offline tests from `modeling_agent/`:

```bash
uv run --with pytest python -m pytest tests
```

To check only ChimeraX startup and configuration transport, without opening any
structure or map data:

```bash
CRYOPILOT_TEST_CHIMERAX=1 uv run --with pytest python -m pytest tests/test_chimerax_support.py
```

Optional smoke tests exercise VESPER (where it is installed) and ChimeraX, plus a
public crambin sequence search/download from PDB. They do not submit CryoZeta jobs:

```bash
CRYOPILOT_TEST_VESPER=1 CRYOPILOT_TEST_PDB=1 CRYOPILOT_TEST_QSCORE=1 uv run --with pytest python -m pytest tests
```

## Files

```text
modeling_agent/
  modeller.py             terminal entry point
  modeling_harness.py     the recursive language-model loop: run_code, view_image, rlm
  modeling_env.py         the Python namespace for agent code, steps, and the guide
  prompts.py              agent and sub-agent instructions
  tools.py                the modeling functions
  process_group.py        shell commands in their own process group, without credentials
  guides/modeling-guide.md  standard pipeline and expert notes
  cryozeta_client.py      EM-server authentication and job API client
  cryozeta_local.py       CryoZeta on this computer: MSAs, GPU choice, runner
  cryozeta_remote.py      CryoZeta on another computer over SSH
  daq/daq_compute.py      standalone DAQ bridge
  map_utils.py           MRC coordinates, 1 Å resampling, and map-only reflection
  map_views.py            map and map-model images drawn with numpy and matplotlib
  refinement.py           per-residue support, model editing, Phenix and Rosetta refinement
  pdb_homologs.py         experimental PDB search and reference extraction
  vesper_align.py         VESPER fitting and atomic coordinate transforms
  vesper_fit.py           one VESPER fit in a process of its own
  chimerax_support.py     density simulation and Q-score
  handedness.py          matched-coverage DAQ comparison
  vendor/daqcore/         copied DAQ inference code and license
  models/                 local ONNX and MLX DAQ weights
  data/                   downloaded EMDB/PDB example pair
  outputs/                generated DAQ and PyMOL artifacts
  tests/                  offline tests
```
