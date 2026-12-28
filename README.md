![CryoPilot](marketing/thon_rings/logo/keyart_boilermaker_gold.png)

**CryoPilot** uses two language model agents for single-particle cryo-EM. One reconstructs a density map from movies, micrographs or particles in CryoSPARC. The other builds, refines and validates an atomic model against the map.

[Linux x86_64 download](https://cryopilot.vercel.app) · [iPhone app](https://apps.apple.com/app/id6852383767) · [Web app](app/README.md) · [Modeling guide](modeling_agent/README.md) · [Issues](https://github.com/kiharalab/CryoPilot/issues)

To pair your iPhone, open **Settings → iPhone** on your computer, enable iPhone access and scan the QR code in the CryoPilot app. Keep CryoPilot running on the computer while you use the app.

## System requirements

- **Reconstruction** runs on the CryoSPARC Linux host and requires access to its project files and NVIDIA GPUs. Tested on Ubuntu 26.04.1 with CryoSPARC 5.0.2 and 5.1.2.
- **Modeling** also runs on macOS (tested on 26.6.2, Apple M3 Max). Model building uses [CryoZeta](https://em.kiharalab.org). Depending on the task, install PyMOL 3.1.8, ChimeraX 1.12 with QScore, Phenix 2.2 or Rosetta 3.13.
- **Source installation** uses [uv](https://docs.astral.sh/uv/), Python 3.11 and, for the web app, Node.js 20.19+ (20.x) or 22.12+. See the [reconstruction](requirements.txt), [web](app/requirements.txt) and [modeling](modeling_agent/uv.lock) dependencies.

## Installation guide

```bash
git clone --branch v0.7.0 https://github.com/kiharalab/CryoPilot.git
cd CryoPilot
./setup.sh
```

Setup took about 3 minutes on Linux and under 1 minute on macOS, excluding external programs.

## Demo

From the repository root, overlay [PDB 8G3K](https://www.rcsb.org/structure/8G3K) on its [2.2 Å map, EMD-29700](https://www.ebi.ac.uk/emdb/EMD-29700). This example runs on a CPU without an API key or CryoSPARC.

```bash
cd modeling_agent
mkdir -p demo
curl -fsSL https://files.wwpdb.org/pub/emdb/structures/EMD-29700/map/emd_29700.map.gz | gunzip > demo/emd_29700.map
curl -fsSL https://files.rcsb.org/download/8G3K.pdb -o demo/8g3k.pdb
.venv/bin/python - <<'PY'
from tools import render_map_model
print(render_map_model("demo/8g3k.pdb", "demo/emd_29700.map", 0.56, output_dir="demo/views"))
PY
cd ..
```

Expect three PNG overlays (front, side and top) and `overlay_metadata.json` in `modeling_agent/demo/views/`. This took 1–2 seconds on an Apple M3 Max, excluding the 90 MB download.

## Instructions for use

Run `.venv/bin/python app/serve.py` from the repository root or `cryopilot` after installing the Linux executable. Open the printed link and choose **Local** with [Ollama](https://ollama.com/download) or enter an OpenAI, Anthropic or Gemini API key. Then create a project.

- For reconstruction, enter the dataset paths, acquisition parameters and processing goal. Follow the jobs in CryoSPARC.
- For modeling, attach a map and FASTA sequences, specify the resolution and chain copy numbers, and describe the model to build or validate.

To reproduce the paper, use the EMPIAR accessions in Extended Data Table 1 and the inputs and session records in the [data archive](https://kiharalab.org/CryoPilot/cryopilot_data.tar.gz) (57 GB). Start with `index.md`. Agent decisions can vary between runs.

## Citation and license

Punuru, P., Klose, T. & Kihara, D. *Agentic cryo-EM structure determination with CryoPilot* (in submission).

[PolyForm Noncommercial 1.0.0](LICENSE) · [Commercial licensing](COMMERCIAL_LICENSE.md) · [Daisuke Kihara](mailto:dkihara@purdue.edu)
