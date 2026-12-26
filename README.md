# Dendritic spine neck: when does tortuosity change a signal?

**Preliminary, AI-assisted work; not peer reviewed.** The models, the 97 tests,
the measurement code and this README were written by the Devin coding agent
between 2026-12-13 and 2026-12-26; apart from this disclosure, every commit in the history is the agent's.
The human contribution was the source section in `inputs/spine-neck-source.md`
and the scope. The checks below are the agent's own; no result here has been
independently reproduced.

Passive head–neck–dendrite cable plus 1-D diffusion, and a biophysical extension (conductance synapse with Mg²⁺ block, buffered and pumped Ca²⁺).
CPU only, about 5 minutes end to end.

**One command:** `bash reproduce.sh` (needs Python 3.10 with numpy, scipy, matplotlib, nbconvert, ipykernel; nothing is installed or downloaded).
It scrubs the environment, cuts the network where `unshare` allows, runs the script, executes the notebook top to bottom, exports HTML,
runs the tests, replays the saved trace and writes `SHA256SUMS`.

## What is here
| Path | What | Produced by |
|---|---|---|
| `spine_neck_tortuosity.ipynb` | executed notebook (model, experiments, validation, limits, citations) | notebook kernel |
| `export/spine_neck_tortuosity.html` | static export of the executed notebook | nbconvert |
| `spine_neck.py`, `spine_plots.py` | companion script / library and shared figure code | — |
| `spine_biophys.py` | biophysical extension (own `run` / `replay` commands); passive code is untouched | — |
| `results/*/biophys/` | extension tables, per-seed CSVs, figures, `trace_biophys.json`, checks, run log | each producer |
| `build_notebook.py` | regenerates the unexecuted notebook | — |
| `results/notebook/` | tables, per-seed CSVs, figures, trace, checks, run log | **notebook kernel** (`meta.json` → `producer`; figures stamped "notebook kernel") |
| `results/script/` | the same set | **companion script** (figures stamped "companion script") |
| `results/*/per_seed/seed_0N.csv` | 8 seeds × 40 hypothetical spines | each producer |
| `results/*/trace_baseline.json` | replayable trace: `python3 spine_neck.py replay <file>` | each producer |
| `results/*/checks.csv`, `run_log.jsonl` | every validation check with value, tolerance, pass/fail | each producer |
| `results/FAILURES.md` | failures hit during development and what was done | written by hand |
| `results/tests_log.txt`, `replay_log.txt`, `reproduce_log.txt`, `environment.json` | raw logs of the last `reproduce.sh` | reproduce.sh |
| `tests/` | 97 `unittest` tests (23 passive, 17 extension, 11 H01, 12 decomposition, 12 MICrONS and comparison, 13 arbors, 9 density): `python3 -W ignore -m unittest discover -s tests -v` | — |
| `provenance/` | dependency provenance / integrity / risk report and its checker | — |
| `inputs/spine-neck-source.md` | the source section supplied by the user | user |

## Experiments (what varies / what is fixed)
| | Varied | Held fixed | Co-varies |
|---|---|---|---|
| A | tortuosity 1–3, so arc length | endpoint separation 0.8 µm, uniform 100 nm diameter, head, dendrite, ρ, Rm, Cm, D, stimulus | neck length, membrane area, volume |
| B (negative control) | centre-line shape | arc length 1.2 µm, 100 nm cross-section, everything else | endpoint separation, tortuosity |
| C | Gaussian constriction depth, width, position | arc length 1.2 µm, tortuosity 1.5, everything else | neck volume and area (slightly) |

## Biophysical extension (notebook section 12)
| | Varied | Held fixed |
|---|---|---|
| bA / bB / bC / pair | same necks as passive A / B / C / bottleneck pair | synapse, buffer, pump parameters |
| iso-R | arc length with diameter ∝ √L, so resistance is identical (229 MΩ) | everything else; neck area and volume co-vary |
| γ sweep, g sweep, Mg control | pump velocity; peak AMPA conductance; Mg block frozen at rest | everything else |

All synapse, buffer and pump values are hypothetical round numbers, so effect sizes are illustrative. The Mg²⁺ block uses the functional form of
Jahr & Stevens (1990, J. Neurosci. 10:3178) with constants as commonly quoted, not re-read from the paper.

## Measured human necks: H01 (notebook section 13)
Geometry from the public H01 human temporal-cortex connectome (Shapson-Coe et al., Science, https://doi.org/10.1126/science.adk4858; CC BY 4.0;
https://h01-release.storage.googleapis.com/landing.html). 1,560 postsynaptic sites on 12 proofread cells were sampled; spine necks that pass the
measurement rules are run through the passive and biophysical models. Only the neck geometry is measured; every electrical, synaptic and Ca²⁺ value is hypothetical.

| Path | What |
|---|---|
| `h01_reader.py` | read-only reader for the H01 segmentation (anonymous HTTPS range requests; no third-party reader) |
| `h01_spines.py` | shaft / spine / neck measurement on a voxel mask, plus the synthetic phantom generator |
| `h01_fetch.py` | **the only step that uses the network**: samples sites, downloads cutouts, measures. Already run; not part of `reproduce.sh` |
| `h01_model.py` | offline: `run` (models + analysis + checks) and `remeasure` (re-measure bundled cutouts from the voxels) |
| `h01_data/cutouts/` | the 1,560 downloaded segmentation cutouts (bit-packed masks), hashes in `h01_data/CUTOUTS.sha256` |
| `h01_data/candidates.csv`, `profiles/` | status and scalars for every sampled site (rejections included); neck profiles |
| `h01_data/superseded/` | first measurement pass with the earlier shaft rule (67 accepted) and the download log |
| `results/*/h01/` | per-spine table, per-cell CSVs, phantoms, checks, figures, from each producer |
| `results/failures/` | checks and phantom table from the first H01 model run, in which 5 checks failed |

`H01_REMEASURE=1 bash reproduce.sh` additionally re-measures all cutouts from the voxels (about 25 min). To re-download instead:
`python3 h01_fetch.py --cells 12 --per-cell 130 --seed 0 --out h01_new` (needs network, about 25 min download plus 25 min measurement).

## A second volume: MICrONS mouse visual cortex (notebook section 15)
The same measurement, models and decomposition on the MICrONS "minnie65" volume (MICrONS Consortium, Nature 640:435–447, 2025,
https://doi.org/10.1038/s41586-025-08790-w; https://www.microns-explorer.org/cortical-mm3), public flat segmentation `seg_m1300` at 8 × 8 × 40 nm.
1,560 postsynaptic sites on 12 neurons were sampled; 586 passed the measurement rules and 525 have a head at least twice the neck width.

| Path | What |
|---|---|
| `h01_reader.py` | now dataset-parametrised: `use("h01")` or `use("microns")` |
| `microns_fetch.py` | **the only MICrONS step that uses the network** (anonymous HTTPS). Already run; not part of `reproduce.sh` |
| `microns_data/candidates.csv`, `profiles/`, `fetch_meta.json`, `scan_meta.json`, `fetch.log` | status and scalars for every sampled site (rejections included), neck profiles, what was read |
| `microns_data/CUTOUTS.sha256` | hashes of the 1,556 downloaded cutouts, which are **not in the repository** (see below) |
| `compare_datasets.py` | offline: H01 against MICrONS, medians with intervals, variance shares, factor split of the difference |
| `results/*/microns/`, `results/*/microns_decomp/`, `results/*/compare/` | tables, checks and figures from each producer |
| `results/failures/microns_first_run/` | checks and phantom table from the first MICrONS model run, in which 5 checks failed |

Differences from the H01 sample that limit the comparison:
* **Cells are not proofread.** The proofread-cell list is behind an account-gated service and was not used. Cells were drawn at random from those with exactly
  one nucleus, classified as a neuron, in the public tables.
* **Cell ids come from an older segmentation state.** Only 184 of 1,560 sampled sites have the table's cell id in `seg_m1300`. Ids are used to group synapses;
  the object measured is the `seg_m1300` segment at the postsynaptic point. Per cell, 64 to 102 of 130 sites fall on one segment and the rest on small fragments.
* **Sections are 40 nm** (H01: 33 nm). Median measurement bias on phantoms is the same as at 33 nm, but 3 of 44 phantoms fail individually
  (a 30 nm pinch severed or read 39 % too wide; one tortuosity-2 neck short-cut), see `results/FAILURES.md` #20.
* **Licence.** A citation policy is stated (https://www.microns-explorer.org/citation-policy); no redistribution licence was found. The voxel cutouts, the
  nucleus table and the sampled synapse rows are therefore kept out of the repository; derived measurements are included.
  `python3 microns_fetch.py` re-downloads them (about 1 min scan of 1.7 GB of the 51 GB synapse table, then about 1 hour).

A difference between the two samples is not established as a species difference.

## Spine density (notebook section 17)
Spines per µm of dendrite, counted along stretches of dendrite in both segmentations. Geometry is measured; the counting rule is declared in
`spine_density.py`. No transmitter identity (dopamine or other) is available in either volume.

| Path | What |
|---|---|
| `spine_density.py fetch` | **the only density step that uses the network** (anonymous HTTPS). Already run (H01 11 min, MICrONS 18 min); not part of `reproduce.sh` |
| `spine_density.py run` | offline: synthetic validation, per-cell densities, two-level bootstrap, sensitivity, checks |
| `h01_data/stretches.csv`, `microns_data/stretches.csv` | every attempted stretch with status (rejections included) and counts |
| `*/stretch_spines/` | length, volume and position of every counted protrusion |
| `h01_data/stretches/` | the 4.4 µm H01 voxel boxes (CC BY 4.0, 32 MB). MICrONS boxes are **not in the repository**; hashes in `microns_data/STRETCHES.sha256` |
| `results/*/density/` | tables, checks and figures from each producer |
| `results/failures/density_first_counter/` | synthetic test of the first counter, which read dense dendrites 16 % low |

Result: H01 0.60 spines/µm (95 % interval 0.39-0.80; 497 spines on 829 µm, 12 cells, per-cell range 0.03-1.17); MICrONS 0.89 spines/µm (0.64-1.17; 809 spines on
903 µm, 12 cells, per-cell range 0.22-1.78). About 45 % of the counted protrusions run out of the 4.4 µm box; some of these may be thin branches, not spines. Leaving them all out gives 0.32 (H01) and 0.55 (MICrONS) spines/µm, so the count is uncertain by about that much beyond the interval. Other limits: a lower bound in another respect (detached spines are not counted; the counter reads synthetic dendrites 6 % low overall and
up to 20 % low when dense); stubby bumps under 300 nm are excluded; stretches start next to sampled synapses, so densely innervated dendrites are
over-represented; cells were not selected by type; MICrONS cells are not proofread. The difference between volumes is not established as a species difference.

## Real dendritic arbors (notebook section 16)
The straight hypothetical dendrite is replaced by reconstructed arbors from the Allen Cell Types Database (© 2015 Allen Institute for Brain Science,
celltypes.brain-map.org): 10 spiny neurons from human middle temporal gyrus and 10 from mouse primary visual cortex, each with 40 sampled dendritic sites.
H01 necks are placed on the human arbors and MICrONS necks on the mouse arbors (every neck at every site; the necks and arbors are not from the same cells).

| Path | What |
|---|---|
| `arbor_fetch.py` | **the only arbor step that uses the network** (anonymous HTTPS to api.brain-map.org). Already run; not part of `reproduce.sh` |
| `arbor_data/swc/*.swc`, `cells.csv`, `fetch_meta.json` | the 20 reconstructions as downloaded, with specimen metadata, sizes and SHA-256. Allen Institute Terms of Use (https://alleninstitute.org/terms-of-use/): research / noncommercial use, citation required |
| `arbor_model.py` | offline: passive tree solve per arbor, loads at each site, every neck on every site, variance partition, analytic checks |
| `results/*/arbor/` | tables, checks and figures from each producer |
| `results/failures/arbor_first_run/` | checks from the first arbor run, in which 4 checks failed |

Result (arbor shape and neck geometry measured; membrane, cytoplasm, buffer and pump parameters hypothetical; steady state): Ca²⁺ retention is set by the neck
(92-94 % of variance; position on the arbor 3-5 %), while the electrical outputs depend on position: the input resistance a spine sees spans more than a decade
across sites, position carries 99 % of the variance in head input resistance, 91-94 % in head-to-soma attenuation and 29-50 % in the head-to-dendrite voltage drop.
Limits: reconstructed diameters come from light microscopy and scaling them by 0.75 or 1.5 changes both loads by about 0.6 to 2 times; spines are not in the
reconstructions, so their membrane is not added; no active conductances; no time dependence.

## Geometry decomposition (notebook section 14)
`geom_decomp.py` separates five neck factors — path length, mean diameter, bottleneck depth (minimum ÷ mean diameter), diameter variability (SD ÷ mean)
and tortuosity — using matched synthetic necks `d(x) = d_min + h|x|^k`, and reports electrical outputs (neck resistance, head→dendrite voltage drop,
head input resistance) separately from diffusive ones (Ca²⁺ retained in the spine, Ca²⁺ reaching the dendrite, head Ca²⁺ dwell time).

| Path | What |
|---|---|
| `results/*/decomp/factorial_runs.csv`, `factorial_effects.csv` | 2⁵ factorial (two tortuosity conventions): all 32 necks and every main / interaction effect on ln(output) |
| `results/*/decomp/shapley_spines.csv`, `per_cell/`, `shapley_shares.csv` | per-spine attribution for the 451 measured necks; variance shares with spine- and cell-resampling intervals |
| `results/*/decomp/measurement_error_shares.csv` | shares after re-drawing descriptors from the phantom measurement-error model |
| `results/*/decomp/matched.csv`, `match_fidelity.csv` | each measured neck against its matched synthetic counterfactual |
| `results/*/decomp/convergence.csv`, `convergence_orders.csv`, `transient_check.csv`, `checks.csv` | closed-form cylinder comparison, mesh convergence, steady-state vs time-domain |

Run alone (offline, about 2 min): `python3 -W ignore geom_decomp.py run`.

## Scope
All dimensions outside the H01 section are hypothetical; ρ = 1.5 Ω·m, 0.8 µm, tortuosity 1.5 and 100 nm are the source's illustrative assumptions. No measurements were
taken from the cited papers (Araya et al. 2006, https://pmc.ncbi.nlm.nih.gov/articles/PMC1693855/ ; Tønnesen et al. 2014,
https://www.nature.com/articles/nn.3682), which were not opened. The baseline model is passive and linear; the extension adds only synaptic conductances and a linear buffer-and-pump calcium model. There are no
voltage-gated channels, receptor kinetics or 3-D field solve; the curvature correction in experiment B is an analytical estimate. Nothing here supports a disease-specific conclusion.
