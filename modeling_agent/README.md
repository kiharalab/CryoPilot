# Cryo-EM Modeling Agent

A deliberately small terminal agent for cryo-EM structure modeling and model
validation. It uses
`gpt-5.5` by default, a Claude model such as `claude-sonnet-5-5` with
`MODELING_MODEL` and `ANTHROPIC_API_KEY`, or a Gemini model such as
`gemini-4-neon` with `MODELING_MODEL` and `GEMINI_API_KEY`, and exposes these
local tools:

- `read_file`
- `write_file`
- `bash`
- `grep`
- `view_image`
- `search_pdb_homologs`
- `download_pdb_homolog`
- `run_qscore`
- `compare_map_hands`
- `run_daq`
- `render_pdb`
- `flip_map`
- `align_model_to_map`
- `render_map_model`
- `submit_cryozeta`
- `check_cryozeta_job`
- `wait_for_cryozeta`
- `download_cryozeta_result`

`run_daq` resamples maps to 1 Å in physical coordinates before inference and
writes separate `candidate_NNN/` artifacts for each model alternative. CSV and
summary AA, Cα, SS, and supplementary combined scores are raw; optional smoothing
is separately labeled. Profiles have one row per chain and separate AA/CA/SS
panels against residue numbers, retaining insertion codes. Unscored residues
remain missing and have zero occupancy in annotated PDB/mmCIF files. SS uses a
Cα-distance heuristic, not DSSP. The grid reference is the average prediction
over sampled map points above the contour, so this bridge is not numerically
identical to original DAQ model-position normalization.

Before the first CryoZeta job, the agent searches **experimental PDB only** for
each unique supplied protein sequence. The search records assembly copy counts,
sequence identities, aligned coverage, and query/subject alignments. It downloads
one resolved polymer copy per selected reference, rather than the whole PDB
entry. No AFDB search or ESMFold2 prediction is used. No suitable reference,
unavailable search/scoring, or inconclusive handedness evidence leads to the
CryoZeta fallback on the original map, with the hand labeled provisional.

`flip_map` writes a map-only reflection and records its physical transform;
original inputs and protein chirality are preserved. `align_model_to_map` uses
[VESPER](https://github.com/kiharalab/VESPER), a fast implementation
of VESPER, for rigid-body alignment. It runs inside ChimeraX as the Toolshed
bundle (`toolshed install VESPER`) with VESPER's own search and DOT score
(`vesper original -M V`). ChimeraX `molmap` simulates the selected model's
density; VESPER searches its placement in a canonicalized, 1 Å experimental
map, and its physical rotation/translation is applied to the atomic coordinates.
The tool retains alternative placements, fitted mmCIFs, the settings, and the
VESPER version and compute backend. Reflections and nonrigid atomic
transforms are rejected.

The PDB reference is fitted independently to both hands with equivalent VESPER
settings, and the agent compares the DOT score and Z-score of the best placement
in each hand. It checks the overlays before choosing a hand. Fitting defaults are
a 2 Å translation grid, 30° initial angular sampling, bandwidth 4, and ten
retained placements; the agent can repeat both fits at a finer grid when needed.
`run_qscore` uses the ChimeraX QScore bundle with fixed sampling settings and
saves raw per-atom scores, including missing coverage, for judging local fit.
QScore uses the ChimeraX implementation, which differs slightly from the original
MapQ sampling algorithm.

`render_map_model` uses headless PyMOL to return three density-overlay views,
with optional residue selections for local inspection. Whole-model views show
the full density; focused views carve density around the selected atoms.
`render_pdb` renders the model alone, which is not evidence of map fit. DAQ
coloring is red low / white zero / blue high, with unscored residues gray.
All image tools return PNGs to the model's visual context.
On module-based clusters such as Zebra, the default `/usr/local/bin/pymol`
starts interactive Bash and can suspend background agents. The tools resolve
the module-provided noninteractive executable instead; `PYMOL_EXECUTABLE` may
also specify that executable explicitly.

After CryoZeta completes, the agent independently fits each candidate to both
hands with VESPER and computes DAQ with equivalent settings. `compare_map_hands`
rejects mismatched settings or residue identities and saves paired coverage and
the 19-residue mean AA DAQ in each hand. The tool reports the evidence; the agent
weighs it with the reference fit and the overlays. If it decides the other hand
is better, it can submit the saved map copy to CryoZeta with the same complete
assembly FASTA and resolution. A map flip or rigid fit of the old model is not
the final result. A validation-only request returns a recommendation without
submitting a job.

The LLM orchestrates the workflow from `prompts.py`; tools compute searches,
transforms, scores and the comparison deterministically. Submission order,
visual evidence review, and job-history bookkeeping are prompt requirements,
not a separate enforced state machine. Existing artifacts are not recomputed.
Both the terminal and app default to a 160-turn limit to accommodate the
precheck and validation of one corrective rerun; the app also keeps
conversation memory in SQLite and accepts an explicit turn-limit override.

`bash` runs bounded local command-line workflows from an in-workspace working
directory. It returns stdout, stderr, and the exit code, and strips
credential-like environment variables before launching the subprocess.

The CryoZeta tools authenticate with the Kihara Lab EM server, submit a map
plus protein/DNA/RNA FASTA inputs, check job state, and download a completed
mmCIF model. Credentials are read by deterministic client code and are never
accepted as agent tool arguments.

With `CRYOZETA_MODE=local`, the same four tools run CryoZeta on this computer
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

With `CRYOZETA_MODE=remote`, the tools run CryoZeta on another computer over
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

The terminal streams observable agent activity while the run is in progress:

- model-provided reasoning summaries under `[reasoning]`
- tool names and bounded arguments under `[tool]`
- bounded tool results under `[tool result]`
- the final response under `[answer]`

Reasoning summaries explain the agent's approach without exposing private
hidden chain-of-thought. Image payloads are shown as readable markers rather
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

VESPER is a ChimeraX bundle (ChimeraX 1.11 or newer). Install it once:

```bash
chimerax --nogui --exit --cmd "toolshed reload available; toolshed install VESPER"
```

It picks a backend itself: Metal on a Mac, CUDA on an NVIDIA GPU (RTX 20 series
or newer, driver for CUDA 13) once its libraries are installed with
`chimerax --nogui --exit --cmd "vesper install cuda wait true"`, and CPU
threads otherwise. Set `VESPER_BACKEND` (`cuda`, `metal`, `vulkan`, or `cpu`) to
choose one, and `CUDA_VISIBLE_DEVICES` to choose the GPU on a shared machine.
VESPER is licensed under GPL-3.0.

The process reads `OPENAI_API_KEY` from the environment. It does not copy or
write the key.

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
with an error. Ctrl-C stops the local wait without cancelling the remote job.

After `uv sync`, this equivalent command also works while the virtual
environment is active:

```bash
python modeller.py "validate the model data/8g3k.pdb with map data/emd_29700.map please and make a nice plot and visualization"
```

The bundled example pair is EMDB EMD-29700 with its fitted PDB model 8G3K.
The depositor-recommended contour is `0.56`; include it in a request if you want
the agent to pass that exact value to DAQ.

## Layout

Run offline tests from `modeling_agent/`:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

To check only ChimeraX startup and configuration transport, without opening any
structure or map data:

```bash
CRYOPILOT_TEST_CHIMERAX=1 .venv/bin/python -m unittest discover -s tests -p test_chimerax_support.py -v
```

Optional smoke tests exercise installed VESPER, ChimeraX and PyMOL, plus a
public crambin sequence search/download from PDB. They do not submit CryoZeta jobs:

```bash
CRYOPILOT_TEST_VESPER=1 CRYOPILOT_TEST_PDB=1 CRYOPILOT_TEST_QSCORE=1 CRYOPILOT_TEST_PYMOL=1 .venv/bin/python -m unittest discover -s tests -v
```

## Files

```text
modeling_agent/
  modeller.py             terminal entry point
  agent_models.py         the model for a model name: OpenAI, Claude, or Gemini
  claude_model.py         Claude models through the Anthropic Messages API
  gemini_model.py         Gemini models through the Gemini API
  prompts.py              concise agent instructions
  tools.py                local agent tools
  cryozeta_client.py      EM-server authentication and job API client
  cryozeta_local.py       CryoZeta on this computer: MSAs, GPU choice, runner
  cryozeta_remote.py      CryoZeta on another computer over SSH
  daq/daq_compute.py      standalone DAQ bridge
  map_utils.py           MRC coordinates, 1 Å resampling, and map-only reflection
  pdb_homologs.py         experimental PDB search and reference extraction
  vesper_align.py    VESPER fitting and atomic coordinate transforms
  chimerax_support.py     density simulation, Q-score, and VESPER bridge
  handedness.py          matched-coverage DAQ comparison
  vendor/daqcore/         copied DAQ inference code and license
  models/                 local ONNX and MLX DAQ weights
  data/                   downloaded EMDB/PDB example pair
  outputs/                generated DAQ and PyMOL artifacts
  tests/                  offline tests, including both CryoZeta clients
```
