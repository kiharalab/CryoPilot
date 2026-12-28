# Changelog

What changed in each CryoPilot release. The website and the app show these notes
as plain text, so write them for the people who use CryoPilot, without Markdown.

## 0.7.0 - 2026-12-29

- Steer a running agent at its next step or queue a message for its next turn. Review pending messages on the web or iPhone and resume held work after a stop or restart.
- Answer an agent's question with a suggested choice or your own words. Queued messages wait for your answer.
- Choose which questions, run completions, errors and spending pauses to hear about on iPhone. Background notifications require a relay configured for Apple Push Notification service.
- Open a side chat to ask about the current session while the main agent keeps working. Bring a reply back to the main conversation when you choose.
- Connect the CryoPilot iOS app from Settings > iPhone using a QR code over an end-to-end encrypted relay, without opening ports on your computer. Self-hosted labs can configure a custom relay address and optional access token.
- Mobile viewers can request compressed map overviews and full-resolution close-ups without downloading the entire map.
- Redesigned the first-run setup, sign-in, license and iPhone pairing screens with shorter text, smoother transitions and reduced-motion support.
- Added gpt-6.3-astra, claude-opus-5-6 and claude-sonnet-5-6 to the default model list and pricing table.
- Added Anthropic server-side fallback handling for biology safety declines, keeping declined-attempt usage and fallback notes in the session log.

## 0.6.8 - 2026-12-25

- Both agents can run local language models through Ollama in the app and the terminal. Local inference needs no hosted API key.
- Open Settings > Local models to download Muse Glimmer, Gemma or Qwen, test tool calling and add models to the session picker. You can also enter a compatible Ollama tag.
- Connect to an existing Ollama server or let CryoPilot manage it. Choose GPUs, context length and generation settings in Runtime.
- Local sessions show generation speed and memory use in place of estimated API costs.

## 0.6.7 - 2026-12-24

- Quick Open finds sessions, projects, files, jobs and commands. Use Command P on Mac or Control P on Linux.
- The sidebar groups active and paused sessions separately. Pin sessions, archive them or spot unseen updates.
- The workbench remembers tabs per session. Drag to reorder, pin a tab, reopen closed tabs or turn off Follow agent. File previews flag changes on disk.
- The viewer clears when you switch sessions or projects. DAQ links keep the selected result until you choose Follow latest. Show maps opens the selected job.
- CryoPilot checks attachment contents before reusing a name and rejects simultaneous sends to the same session. Edits made during a send stay in the composer.
- Session links open the correct project. The sidebar removes deleted sessions and idle agents no longer look busy in Maps or Workflow.

## 0.6.5 - 2026-12-23

- Sessions waiting for your next message no longer count as working agents or block a restart after an update.
- CryoPilot shows turns paused at a spending limit separately. Resume or stop those turns before restarting.
- CryoPilot prevents restarts while it accepts a message or starts a session.

## 0.6.4 - 2026-12-23

- The Linux executable now runs both agents directly in the terminal. Use cryopilot reconstruct or cryopilot model. Running cryopilot on its own still opens the web app.
- Reconstruction and modeling now use the same engine to run tools, track sub-agent calls and save each turn.
- The web app now reports an error if it cannot save the final reconstruction checkpoint. Previously, it could show the turn as complete.

## 0.6.3 - 2026-12-19

- Fixed: when the modeling agent changes the level of a map that the viewer already shows, the viewer now shows the new level. Before, the level control kept the old level, and the agent's change was lost.
- New: the modeling agent can give a map level in sigma, which is the scale of the viewer's level control.
- Fixed: maps on network drives that do not allow memory-mapped files, such as some FUSE mounts, now open in the viewer.

## 0.6.2 - 2026-12-14

- New: the modeling agent can use the workbench panels. It can show a model and a map in the viewer, colour a model by its DAQ scores in the DAQ tab, open a sequence or an alignment, and focus a residue. It can also read what the panels show, including the residue that you clicked, and save a picture of the viewer to look at. The tabs follow the agent while it works, and each session keeps its panels when you open it again.
- New: Sequence and MSA tabs in the workbench. The Sequence tab shows FASTA sequences, matches each sequence to a chain of the model in the viewer, and can colour residues by DAQ score. The MSA tab shows A3M, Stockholm, Clustal, and aligned FASTA files, with conservation above the columns and colours by residue type or by identity to the query. Click a residue in either tab to focus it in the viewer. A residue that you focus in the viewer is marked in both tabs.
- New: click a file link in the chat to open the file in the correct tab. Maps and models open in the viewer, DAQ score tables in the DAQ tab, sequences in the Sequence tab, and alignments in the MSA tab. Other files open in a preview tab. A click on a file in the Files tab does the same.

## 0.6.1 - 2026-12-14

- New: Settings > My models. Search the list of every model that CryoPilot supports, select the models you want, and click "Add to my models". The model menu for a new reconstruction or modeling session shows only the models in this list. Each provider shows whether its API key is set. Your list starts with the models that the menu showed before, so nothing changes until you edit it. A session that uses a model that is not in your list continues to run.

## 0.6.0 - 2026-12-12

- Changed: the modeling agent now works like the reconstruction agent. It writes and runs short Python steps that call the modeling functions, and it can give one part of the work, such as checking one candidate model, to a sub-agent with a fresh context. It works step by step with you, or on its own when you ask it to.
- New: when it builds a model, the modeling agent follows a modeling guide: a standard pipeline of ten stages, from checking the inputs to the final validation, and notes from experienced modelers. It reads each stage before it starts it, and it writes down why when it departs from one.
- New: the modeling agent reads a map's header, value statistics, and surface-area curve to choose the contour. It lists weak regions from any per-residue table and removes only the regions that it or you choose. No fixed cutoff removes residues.
- Changed: in the modeling chat, each code step is a card that holds the functions it ran. Each function step has a mark that shows whether it finished, failed, or was stopped, and a sub-agent's work is a block inside the step that started it. A step appears when it finishes, so the text no longer types out live.
- Changed: a modeling session that continues after CryoPilot restarts keeps its conversation, but the Python variables of the earlier run are gone.
- Changed: Stop now also ends the commands that the modeling agent was running.
- Changed: modeling sessions made before 0.6.0 can only be viewed. To continue one, start a new modeling session in the same project. It sees the same files.

## 0.5.3 - 2026-12-10

- Changed: VESPER, which fits models into maps, is now built into CryoPilot with the NVIDIA CUDA libraries it uses, so you do not need to install anything in ChimeraX for it. It uses an NVIDIA GPU (RTX 20 series or newer, with a driver for CUDA 13) and the CPU otherwise. Settings shows the GPUs it can use. The download is larger: about 500 MB, and about 1.3 GB after the first start.

## 0.5.2 - 2026-12-08

- New: more ways to look at maps and models in the workbench viewer. Open "More settings" on a layer. A map can show as a surface or a mesh, can show only the density within 1 to 8 Å of the visible models, and can have a second, see-through level for weak density. A model can show as cartoon, sticks, putty, spheres, or a surface. You can colour it by chain, DAQ score or B-factor, pLDDT, secondary structure, rainbow, residue, hydrophobicity, entity, or element, and you can show or hide single chains, ligands, and waters. The Slab button in the toolbar cuts the view to a slice in depth.
- Changed: the modeling agent fits models into maps with a faster VESPER, which needed a separate installation in ChimeraX. 0.5.3 builds it into CryoPilot.
- Fixed: a map or model file dropped on the viewer now appears in the layer list, so you can hide or remove it. The viewer opens .mrc, .map, and .ccp4 maps and .pdb, .cif, and .bcif models, and it tells you when it cannot open a file.
- The experimental processing guide now asks for templates that show at least two views of the particle, and it checks the template picks in 2D before 3D.

## 0.5.1 - 2026-12-04

- Fixed: CryoPilot could not connect to CryoSPARC 5.1 when a project had the import status "accepted", which CryoSPARC gives to a project that was imported with Force Import. The connection test, the project list, and new sessions failed with a validation error. CryoPilot now reads such projects. It also accepts other new values that a newer CryoSPARC sends, so one new value does not stop a session.
- Fixed: for a project with an import job made in CryoSPARC 5.1, CryoPilot could not read the job list from CryoSPARC. It read the jobs from the project folder and showed a warning, or it showed an error when the project folder was not on the same computer.

## 0.5.0 - 2026-12-03

- New: the reconstruction agent can run RELION jobs beside CryoSPARC: Blush refinement, 3D classification without alignment, multi-body refinement, CTF refinement, and Bayesian polishing. The project stays in CryoSPARC. The agent sends particles and maps to RELION, and the results come back to the CryoSPARC project as jobs. "Use RELION" in Settings > Reconstruction is on by default, and a session uses RELION only when it is found on the computer where CryoSPARC runs. The same section has an optional setup command, for example a module load line, and the GPUs that RELION may use.
- New: the workbench has a Workflow tab. It shows a reconstruction session as one graph of its CryoSPARC jobs, its RELION jobs, and the analysis steps that the agent did in its own code. An arrow shows which job's data went into which job. Click a card to see its details and to highlight everything before and after it. The tab only shows the run: the agent does not see or use it.
- The model menus offer GPT-6.2 Astra and GPT-6.2 Sol, and the cost estimates use the current list prices.

## 0.4.2 - 2026-12-02

- The experimental processing guide (Settings > Reconstruction, "Self-evolution summary") is updated for CryoSPARC 5.1. It now has the reconstruction agent detect junk on every dataset and mask it out in CTF estimation, denoising, picking and extraction, and pick particles on denoised micrographs by default. It also uses the 5.1 job and parameter names and the defaults that changed in 5.1. The general guide, which is the default, is unchanged.

## 0.4.1 - 2026-12-01

- New: CryoZeta can run on another computer over SSH, for example a GPU server or a DGX Spark. In Settings > Modeling, set "Run CryoZeta on" to "Over SSH", then enter the computer and its CryoZeta folder. CryoPilot connects with an SSH key, sends each job there, and brings the models back. Nothing needs to be installed on that computer except CryoZeta and Python.
- New: Settings > Modeling has a setup guide. It walks you through installing CryoZeta on this computer or on another one, and through setting up the SSH key that another computer needs.
- CryoZeta jobs on one computer now wait for the same GPUs, whichever session or computer sent them.

## 0.4.0 - 2026-11-30

- CryoPilot has a new logo: the Purdue P drawn in the cells of a hexagonal cryo-EM grid.
- The logo beside the CryoPilot name comes alive while an agent works. It thinks while the model works, watches while a step or a CryoSPARC job runs, and smiles when the run finishes.
- The light and dark themes now use Purdue's black and gold.
- Settings and the first setup are easier to read: longer explanations now open from the info icon beside each title.
- New: both agents can run on Google's Gemini 4 models. Add a Gemini API key in the first setup or in Settings, under Accounts, then choose a Gemini model when you start a session.
- New: CryoZeta can run on your own computer instead of the Kihara Lab EM server. Turn on "Run CryoZeta on this computer" in Settings > Modeling, then choose the CryoZeta folder and the GPUs it may use. The alignments it needs come from a ColabFold server, and the agent works the same way in both places.

## 0.3.8 - 2026-11-19

- The viewer has a style control for each model: cartoon, sticks, or both.
- A model with two-character chain names, such as A0, now shows as a clean cartoon when you colour it by DAQ score. Before, it was covered in sticks, and its chain colours and residue focus did not work.
- CryoPilot checks for a newer version each time it starts, and Settings > About has a Check for updates button.

## 0.3.7 - 2026-11-10

- New: Settings has an Experimental section. Turn on experimental features to let new reconstruction sessions search the web, search papers in Europe PMC, and read public web pages, for example the CryoSPARC guide or a methods section. Neither service needs an account, and the run report notes when a session used them.

## 0.3.6 - 2026-11-09

- Each session has a run report: the final map or model, its FSC or validation numbers, the jobs and parameters that led to it, the software versions, the cost, and a draft Methods paragraph. You can also download the whole conversation.
- CryoPilot can alert you through a webhook or by email when a run finishes, asks a question, fails, or pauses. Set it up in Settings, under Alerts.
- The message box shows what a session has cost so far, estimated from list prices. A spending limit pauses a run before its next model request, and you can raise it to continue.
- The status line now says what a run is waiting for, including which CryoSPARC jobs are queued or running and for how long.
- The sidebar stays up to date for sessions that are not open, and an agent that crashes now shows as an error.

## 0.3.5 - 2026-11-04

- CryoPilot tells you when a newer version is available and shows what changed.
- Update with one click in the app, or run cryopilot update in a terminal. Your projects, sessions, and settings stay as they are.
- An update checks the download before it changes anything, and a failed update leaves your current version as it was.
- Updates and the installer remove the files of older versions, so they no longer fill your disk. The installer now keeps the program as cryopilot-linux-x86_64.

## 0.3.4 - 2026-11-03

- First-time setup lets you choose an OpenAI or an Anthropic API key.
- Notes that a Claude model writes before it uses a tool no longer appear in its final answer.

## 0.3.3 - 2026-11-02

- The modeling agent can run on Claude models.

## 0.3.2 - 2026-11-02

- Testing an OpenAI key no longer fails with a certificate error on Ubuntu and Debian.

## 0.3.1 - 2026-10-30

- Continue from a CryoSPARC project that a person or an earlier session already started.
- GPT-6 models no longer reject large images.

## 0.3.0 - 2026-10-30

- The reconstruction agent can run on Claude models.
- Choose from the latest Claude and GPT models.
- The app works on phones.

## 0.2.0 - 2026-10-27

- CryoPilot is released under the PolyForm Noncommercial license, which you accept when you first start it.
