# CryoPilot modeling guide

This guide has two parts. Part 1 is the standard pipeline for building a model from a map
and the sequences of the assembly: ten stages, each with its goal, the steps, the
functions to call, and what to record. Part 2 holds the notes of experienced modelers on
each kind of decision. Read each stage before you start it. Depart from a stage when the
data or the user gives a reason, and record the reason in the decision log.

Open a section with `guide_section("Stage 3")` or `guide_section("Map hand")`, and search
with `guide_search("contour")`. `help(name)` gives the full documentation of a function.

# Part 1: The standard pipeline

Keep one output folder for the run, with a subfolder per stage (for example `hand/`,
`cryozeta/`, `candidates/`, `trim/`, `refine/`, `final/`). Relative paths resolve against
the project workspace, so the paths in this guide are relative to the output folder: prefix
them with it (for example `run1/hand/map_flipped.mrc`). A function given no output path
writes under `outputs/`. Start `decision_log.md` at
Stage 1 and add an entry at every decision: what you chose, the evidence, and the
alternatives. Keep the important results in Python variables as you go, but write every
number you will report into a file as well; variables are lost when a session restarts.

## Stage 1: Check the inputs

Goal: know exactly what you model and into which map.

1. List the dataset folder (`sh("ls -la <folder>")`) and read `stoichiometry.json` if it
   is there: component copy numbers, map files, and their provenance.
2. Read the FASTA files with plain Python. The protein FASTA is the complete biological
   assembly, one record per chain copy. Count the records, the unique sequences, and the
   total length, and check them against the stoichiometry. Note expression tags, signal
   peptides, propeptides, and linkers that may have no density.
3. Read each map with `map_info(map_path)`: grid, voxel size, origin, box size, and value
   statistics. Note the resolution the user gives. If there is more than one map version
   (sharpened, unsharpened, half maps), note each and decide which one to model into; you
   may derive one (for example with `phenix.auto_sharpen` or `phenix.local_aniso_sharpen`
   through `sh`) as long as you report what you used.
4. Record in the decision log: the map, the resolution, the assembly composition, and
   anything that does not match.

## Stage 2: Search PDB homologs

Goal: find experimental structures of the same or related proteins, as evidence for the
map hand and for plausibility. They are not a source of coordinates.

1. Call `search_pdb_homologs(protein_fasta_path)`. It searches the experimental PDB for
   each unique protein sequence and reports identity, aligned coverage, and copy counts.
2. Choose suitable hits: high identity and coverage, resolved coordinates, and a domain
   that the map resolution can place. A reliable single domain is enough.
3. Download each chosen hit with `download_pdb_homolog(entity_id)`, each into its own
   folder.
4. An API failure is not a no-homolog result: record it as unavailable. With no usable
   homolog, or for DNA or RNA only, Stage 4 has no homolog evidence; say so.
5. Do not search predicted-structure databases and do not run structure predictors.

## Stage 3: Choose the contour

Goal: the contour level that keeps all macromolecular density and drops the noise.
CryoZeta builds into the density above this level, DAQ samples the map from it, and the
same level is used for every later comparison.

1. Call `map_info(map_path, plot_path="contour/area_curve.png")`. It computes the
   isosurface area and the enclosed volume at 40 levels and shows the plot of area
   against contour.
2. Background noise makes the area large at low levels, and it falls steeply; the first
   knee marks where the noise has gone and the molecular envelope remains. Choose the
   level just to the right of this first knee, at the low-contour end of the curve, not a
   higher level further along it. `suggested_contour` is that level; check it against the
   plot.
3. Call `render_map_views(map_path, contour)`. It shows the map thresholded at the
   chosen level and at 80% and 120% of it, with connected-component counts. Confirm that
   all macromolecular density is enclosed and continuous and that little isolated noise
   remains.
4. Compare the enclosed volume (`volume_at_suggested_A3` or the curve) with the expected
   volume of the assembly: about 1.21 cubic angstroms per dalton, about 110 Da per
   residue.
5. Never raise the level to remove weak but real density: flexible domains, peripheral
   subunits, detergent- or nanodisc-embedded regions, or bound nucleic acid.
6. Record the curve, the knee, the chosen level, and why.

## Stage 4: Check the hand with VESPER

Goal: decide which hand of the map to submit. Ab initio reconstructions have an arbitrary
hand.

1. Keep the original map and write exactly one mirrored copy:
   `flip_map(map_path, "hand/map_flipped.mrc")`.
2. Fit each homolog from Stage 2 into the original map and into the flipped map with
   `align_model_to_map`, with identical settings in both hands: the same resolution,
   contour, grid spacing, angular step, bandwidth, and top_n. Use separate output
   folders, for example `hand/original/<homolog>` and `hand/flipped/<homolog>`.
3. Compare the DOT score and the Z-score of the best placement in each hand.
4. Look at the placements with `render_map_model` in both hands, including resolved
   helices and local regions. Both placements must be sensible before you compare the
   scores. When a fit is poor, reduce `grid_spacing` or look at the alternative
   placements, in both hands.
5. Decide. Choose a hand only when the scores and the overlays agree and the difference
   is clear. A small or inconsistent difference leaves the hand unresolved. With no
   usable homolog, or an unresolved hand, submit the original map and mark the hand as
   provisional; Stage 7 checks it again on the built model. Modeling both hands is a
   legitimate use of a CryoZeta job when the hand is genuinely unclear.
6. Record the settings, the scores in both hands, the overlays, and the decision.

## Stage 5: Submit to CryoZeta

Goal: one CryoZeta job on the chosen map, hand, and contour.

1. Submit with `submit_cryozeta(map_path, protein_fasta_path=..., contour_level=...,
   resolution=...)`, with the complete assembly FASTA. Add DNA or RNA FASTA files when the
   assembly has them. The result reports the job ID and how many jobs remain.
2. Write the job to a job history file (for example `cryozeta/jobs.json`): job ID, map
   and hand, FASTA files, resolution, contour, and the reason for the job.
3. Wait with `wait_for_cryozeta(job_id)`. It blocks until the job finishes; a job takes
   one to several hours. `check_cryozeta_job(job_id)` checks once without waiting.
4. Download the result with `download_cryozeta_result(job_id, "cryozeta/<job_id>.cif")`.
   It holds the candidates as models 1 to N (five as a rule).

## Stage 6: Score each candidate and choose the primary one

Goal: a primary candidate chosen on the evidence. Scores of different candidates are
never pooled.

Give every call its own output folder per candidate, as below; every fitted model is
named `aligned_model.cif`, so the folder is what tells them apart.

1. For each candidate n, fit it into the submitted map with
   `fit = align_model_to_map(models, map_path, resolution, contour, candidate_index=n,
   output_dir=f"candidates/c{n}/fit")`.
2. Score each fitted candidate:
   `daq = run_daq(fit["aligned_model"], map_path, f"candidates/c{n}/daq", contour=contour)`,
   `validate_model_phenix(fit["aligned_model"], map_path, resolution,
   f"candidates/c{n}/validation")`, and, for the leading candidates,
   `residue_support(fit["aligned_model"], map_path, contour, f"candidates/c{n}/support.csv",
   daq_scores_path=daq["scoreTable"])`.
3. Look at each one with `render_map_model(fit["aligned_model"], map_path, contour,
   f"candidates/c{n}/overlays")`, as a whole and in weak regions.
4. Choose the primary candidate and say why. Keep the evidence of the others. Combining
   chains or domains from different candidates is possible; check interfaces and clashes
   carefully if you do.

## Stage 7: Check the hand again on the built model

Goal: confirm the hand with the built model, even when Stage 4 chose one.

1. Fit the primary candidate into the submitted map and into its mirrored copy with
   `align_model_to_map`, with identical settings and separate folders:
   `output_dir="hand_check/submitted/fit"` and `output_dir="hand_check/other/fit"`.
   Never mirror the model.
2. Run `run_daq` on both fits with the same contour and settings, into
   `hand_check/submitted/daq` and `hand_check/other/daq`.
3. Call `compare_map_hands(daq_submitted["scoreTable"], daq_other["scoreTable"],
   "hand_check/comparison.json")`. It compares the matched 19-residue mean AA DAQ over
   the residues scored in both hands and reports the coverage.
4. Look at both overlays with `render_map_model` (into `hand_check/submitted/overlays`
   and `hand_check/other/overlays`), including resolved helices.
5. Decide. If the other hand is clearly better, flip the map: take the mirrored copy,
   repeat Stage 3 on it, and submit it to CryoZeta (Stage 5), then continue from Stage 6
   with the new job. Each hand is modeled at most once in a run. If both hands have been
   modeled, compare the two runs and report the uncertainty rather than looping. A tie,
   or a difference without matched coverage, is no reason to flip.
6. Record both means, the delta, the coverage, the overlays, and the decision.

## Stage 8: Decide what to remove

Goal: remove the residues that the map does not support. This is a decision by you and
the user, not a threshold rule.

1. Collect the evidence per residue: run `run_daq` on the primary candidate, then
   `residue_support(model, map_path, contour, daq_scores_path=<daq table>)`. Its table
   has, per residue, the fraction of atoms above the contour, the density at the atoms,
   the raw AA DAQ, the 19-residue mean AA DAQ, and chain breaks.
2. List the candidate regions with `find_regions(table, where)`, for example
   `"fraction_above_contour < 0.5"` with `min_length=3`, or
   `"daq_aa_mean_19 < 0 and fraction_above_contour < 0.6"`. As a reference point, a
   fixed trimming pipeline removed every residue whose 19-residue mean AA DAQ was below
   -0.5. Use that value to orient yourself, not as a rule.
3. Look at each region with `render_map_model(model, map_path, contour, f"trim/views/{i}",
   selection=region)`; the region strings from `find_regions` work as selections. Where
   it helps, add `run_qscore`.
4. Decide. When you work step by step with the user, show the regions and the evidence
   and ask. On an autonomous run, decide yourself and write each region, its evidence,
   and the decision into the decision log.
5. Call `trim_regions(model, "trim/model_trimmed.cif", regions, reason="...")` with the
   regions you chose. It removes exactly those residues and reports the fraction of the
   polymer removed.

Region strings have the form `CHAIN:START-END` or `CHAIN:RESIDUE`, for example `A:12-40`,
`A:7`, `C:-3--1`, or `H:100-100C`. Residues are ordered by number and then insertion
code, with no code first (52, 52A, 52B, 53). A region covers START to END in that order,
both included. A number without an insertion code means the residue without one:
`A:50-52` keeps 52A, and `A:52-52B` covers 52, 52A, and 52B. The regions that
`find_regions` returns cover exactly the residues of its runs.
6. Do not remove residues that DAQ could not score only because they are unscored; check
   the density columns for them. Do not remove well-ordered residues to raise average
   scores.

## Stage 9: Refine

Goal: better local fit and geometry, keeping only the stages that help.

1. Refine in this order: `refine_phenix` (real-space refinement with the Phenix
   defaults) into `refine/1_phenix`, then `refine_rosetta` (density-guided FastRelax)
   into `refine/2_rosetta`, then `refine_phenix` again into `refine/3_phenix`.
2. After every stage, run `validate_model_phenix` and `run_daq` with the same map,
   resolution, contour, and settings, into that stage's folder (for example
   `refine/1_phenix/validation` and `refine/1_phenix/daq`), and look at the overlays
   with `render_map_model` (into `refine/1_phenix/overlays`).
3. Compare the stage with the previous version: `compare_daq_stages(before_table,
   after_table)` for the 19-residue mean AA DAQ on matched residues, and CC_mask,
   clashscore, Ramachandran outliers, and rotamer outliers from the validation.
4. Keep a stage only if the fit holds (CC_mask and the matched DAQ mean improve or stay
   the same) and the geometry does not get worse. Otherwise continue from the previous
   version.
5. If the model is visibly out of density in places, try a stronger Phenix run, for
   example with `run="minimization_global+rigid_body+local_grid_search+adp"` or
   morphing; see "Refinement" in Part 2.
6. Never refine against the other hand's map. Record each stage, its settings, its
   metrics, and whether you kept it.

## Stage 10: Validate the final model and write the deliverables

Goal: an auditable result.

1. Copy the final model to `final_model.cif` in the output folder, in the frame of the map
   you modeled into.
2. Run `run_daq(final_model, map_path, "final/daq", contour=contour)` and
   `validate_model_phenix(final_model, map_path, resolution, "final/validation")`.
3. Make overlays of the whole model and of the weak regions (`render_map_model`), and a
   DAQ-coloured view: `render_map_model(final_daq["scoredPdbs"]["aa"], map_path, contour,
   "final/overlays_daq", color_by_bfactor=True)`, where `final_daq` is the `run_daq`
   result of step 2.
4. Finish `decision_log.md`: each decision, its evidence, and the alternatives, in order.
5. Write `final_summary.json` with the keys listed in "Deliverables" in Part 2.
6. Report the final model, the key decisions, a table of metrics for the CryoZeta model,
   the trimmed model, and each refinement stage, and the remaining weaknesses, with
   exact paths.

# Part 2: Expert notes

## Ground rules for a modeling run

Each run is an independent modeling attempt. Start from the inputs you are given; do not
look for or reuse models, scores, decisions, or CryoZeta jobs from earlier modeling runs
unless the user asks. Experimental structures of these or related proteins may be used to
evaluate a result, so use them as evidence (map hand, domain arrangement, whether a
feature is plausible), never copy their coordinates into the model, and do not use
structure predictors to supply coordinates. Keep everything you produce in the output
folder the user names, with clear subfolders.

## Inputs

The sequence file is the complete biological assembly, one FASTA record per chain copy;
check it against `stoichiometry.json` (component copy numbers, map files, and their
provenance). The dataset folder may also hold an unsharpened map; you may use whichever
map version you judge best, or derive one (for example with `phenix.auto_sharpen` or
`phenix.local_aniso_sharpen`), as long as you report what you used.

## Map and contour

Read the header (voxel size, box, origin) and the density statistics first (`map_info`).
CryoZeta builds into the density above the contour you give it: too high a level loses
weak but real density (flexible domains, peripheral subunits, detergent- or
nanodisc-embedded regions), and too low a level admits noise.

Useful evidence: the isosurface area against the contour (noise makes the area fall
steeply at low levels; the first knee marks where the molecular envelope remains), the
connected-component counts and the largest component's share (`render_map_views`), and
the enclosed volume compared with the expected volume of the assembly (protein occupies
about 1.21 cubic angstroms per dalton; about 110 Da per residue).

Sharpened maps show side chains better but are noisier; unsharpened maps can give better
connectivity in weak regions. Keep the contour fixed when you compare versions of a
model.

## Map hand

Ab initio reconstructions have an arbitrary hand. Evidence you can gather:

- Fit a related experimental structure (`search_pdb_homologs`, `download_pdb_homolog`)
  into the map and into its mirrored copy (`flip_map`) with the same settings
  (`align_model_to_map`), and compare the DOT score and the Z-score of the best VESPER
  placement in each hand. Check the overlays (`render_map_model`) to confirm that both
  placements are sensible.
- Compare the DAQ of a CryoZeta model fitted into both hands (`compare_map_hands`), on
  matched residues with the same settings.
- At better than about 4.5 Å, look at the twist of alpha helices in the model-map
  overlays: they are right-handed.

Weigh the size of each difference and its coverage. If the evidence conflicts or is
weak, say so; modeling both hands is a legitimate use of a CryoZeta job when the hand is
genuinely unclear. Never mirror an atomic model: proteins are made of L-amino acids. If
the map has the wrong hand, flip the map and model into the flipped map.

## Candidates

CryoZeta returns five candidate models that can differ locally or in chain placement. Fit
each to the map, score each (`run_daq`, `validate_model_phenix`, `residue_support`), and
look at them; choose the starting point on the evidence and say why. Scores of different
candidates must never be pooled. Combining chains or domains from different candidates is
possible if you check the result carefully, including interfaces and clashes.

## Assembly sanity checks

Confirm that the chains match the stoichiometry. Look for chain breaks and long Cα-Cα
links (`residue_support` reports them), chains that wander between copies, and segments
that are separate polypeptides in the mature protein but were joined by the model
builder: signal peptides, propeptides, and proteolytic cleavage sites (for example furin
sites) are common, and a builder may connect a segment to the wrong copy across such a
site.

Expression tags, linkers, and other sequence that is present in the construct but
disordered usually have no density; CryoZeta builds every residue it is given, so expect
to find such residues placed outside the density. Fix chain assignments with `edit_model`
or a short gemmi script, and remove unsupported segments with `trim_regions`.

## What to remove

Experienced modelers delete residues the map does not support: disordered termini, tags,
linkers, and loops with no density. Use several lines of evidence: the fraction of atoms
inside the density and the density at the atoms (`residue_support`), DAQ, Q-score
(`run_qscore`), and overlays (`render_map_model`). `find_regions` lists runs of residues
that meet a condition you choose; `trim_regions` removes the regions you decide on.

DAQ leaves residues far from any density unscored; unscored does not mean supported. A
short stretch of low DAQ inside good density may be a local error that refinement or
rebuilding can fix rather than a reason to delete. Do not delete well-ordered residues to
improve average scores. Record every removal and its evidence.

## Refinement

Real-space refinement improves local fit and geometry and can correct errors of about 1-2
Å; it does not fix register shifts, misthreaded loops, or misplaced domains, which need
rebuilding or re-fitting.

`phenix.real_space_refine` (`refine_phenix`) is the standard tool: global minimization
with geometry restraints, local grid search for rotamers, B-factor (adp) refinement,
rigid-body refinement of chains or domains, morphing and simulated annealing for larger
displacements, and options for secondary-structure, Ramachandran, reference-coordinate,
and NCS restraints. NCS constraints help symmetric assemblies; stronger restraints help
at lower resolution or in weak regions.

Rosetta density-guided FastRelax (`refine_rosetta`) gives excellent geometry and can
repair local errors, but in weak or anisotropic density it can over-regularize or drift;
the density weight sets that balance.

Other useful programs, run with `sh`: `phenix.dock_in_map` and ChimeraX fitmap (rigid
fitting of chains or domains), `phenix.fit_loops` (rebuilding short loops),
`phenix.pdbtools` (selections, occupancies, B-factors), `phenix.validation_cryoem`,
`phenix.mtriage` (model-map FSC), `phenix.emringer`, and `phenix.cablam`. Every Phenix
program is on PATH; run any of them with `--help` or `--show-defaults` to see their
options. Rosetta's `rosetta_scripts` is on PATH and its database is in `$ROSETTA3_DB`.

## Judging a model

No single number decides. Map fit: CC_mask and CC_box (B-factor refinement alone can
raise correlations), local fit by DAQ and Q-score, and visual agreement in overlays.

Geometry: as a guide, well-refined cryo-EM models usually reach MolProbity scores below
about 2, clashscores below about 10, more than 95% Ramachandran-favoured residues with
outliers below about 0.5%, rotamer outliers below about 2-3%, and no Cβ deviations, with
lower resolution allowing somewhat worse values.

Compare versions of a model against the same map, contour, and residue set
(`compare_daq_stages`). A small loss in one metric can be worth a clear gain in another;
explain the trade-off you accept. When a step makes the model worse, go back to the
previous version. Re-examine weak regions after each round and stop when further changes
no longer improve the model.

## Visual inspection and the compute node

Visual inspection matters: look at model-density overlays of the whole model and of weak
or suspicious regions (`render_map_model`, optionally coloured by DAQ; `render_map_views`
for maps). A model-only cartoon (`render_pdb`) does not show the fit to density. Treat low
or negative DAQ scores as places to inspect, not as proof of an error.

The compute node has no OpenGL, so do not render isosurfaces with PyMOL or ChimeraX;
ChimeraX is fine without graphics (`chimerax --nogui --offscreen --exit script.cxc`) for
computations such as fitmap, measure, and molmap. Several agents share the node: use at
most 4 processors per program and avoid running several heavy jobs at once.

## DAQ scores

`run_daq` resamples the map to 1 Å and scores each candidate and chain separately. Report
the AA, Cα, and secondary-structure scores separately and emphasize AA; the combined
total is an arithmetic average, not an independently calibrated metric. Base every DAQ
decision, comparison, and reported DAQ value on the 19-residue mean AA DAQ, not on
single-residue raw scores; `compare_map_hands`, `compare_daq_stages`, and
`residue_support` compute it on matched residues. Use the actual residue numbering with
insertion codes, mark unscored residues, and never compare scores by silently dropping
different regions. SS uses a Cα-distance heuristic rather than DSSP; report this
limitation.

## Deliverables

For a model you built or refined on your own, write in the output folder:

- `final_model.cif`: the final single model, in the frame of the map you modeled into.
- `final/daq` and `final/validation`: `run_daq` and `validate_model_phenix` results for
  the final model, with the map and contour you report.
- `decision_log.md`: a chronological record of your decisions, each with the evidence you
  used and the alternatives you considered.
- `final_summary.json` with these keys:
  - `final_model`: path of the final model.
  - `map_used`: path of the map you modeled into.
  - `map_hand`: original or flipped, with the evidence in one line.
  - `contour`: the contour level.
  - `resolution`: the map resolution in Å.
  - `cryozeta_jobs`: job ID, map, contour, and reason for each job.
  - `starting_candidate`: job, candidate index, and reason.
  - `edits`: what was changed or removed and why.
  - `refinement`: each step with its settings, whether you kept it, and why.
  - `final_metrics`: CC_mask, CC_box, MolProbity score, clashscore, Ramachandran
    favoured and outliers, rotamer outliers, raw and 19-residue mean AA DAQ, residues
    modeled and scored.
  - `limitations`: the remaining weaknesses and uncertainties.

Finish with a concise report of the final model, the key decisions, and the remaining
weaknesses, with exact paths.
