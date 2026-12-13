# Dendritic spine neck: when does tortuosity change a signal?

Passive head–neck–dendrite cable plus 1-D diffusion, CPU only, about 70 s end to end.

**One command:** `bash reproduce.sh` (needs Python 3.10 with numpy, scipy, matplotlib, nbconvert, ipykernel; nothing is installed or downloaded).
It scrubs the environment, cuts the network where `unshare` allows, runs the script, executes the notebook top to bottom, exports HTML,
runs the tests, replays the saved trace and writes `SHA256SUMS`.

## What is here
| Path | What | Produced by |
|---|---|---|
| `spine_neck_tortuosity.ipynb` | executed notebook (model, experiments, validation, limits, citations) | notebook kernel |
| `export/spine_neck_tortuosity.html` | static export of the executed notebook | nbconvert |
| `spine_neck.py`, `spine_plots.py` | companion script / library and shared figure code | — |
| `build_notebook.py` | regenerates the unexecuted notebook | — |
| `results/notebook/` | tables, per-seed CSVs, figures, trace, checks, run log | **notebook kernel** (`meta.json` → `producer`; figures stamped "notebook kernel") |
| `results/script/` | the same set | **companion script** (figures stamped "companion script") |
| `results/*/per_seed/seed_0N.csv` | 8 seeds × 40 hypothetical spines | each producer |
| `results/*/trace_baseline.json` | replayable trace: `python3 spine_neck.py replay <file>` | each producer |
| `results/*/checks.csv`, `run_log.jsonl` | every validation check with value, tolerance, pass/fail | each producer |
| `results/FAILURES.md` | failures hit during development and what was done | written by hand |
| `results/tests_log.txt`, `replay_log.txt`, `reproduce_log.txt`, `environment.json` | raw logs of the last `reproduce.sh` | reproduce.sh |
| `tests/` | 23 `unittest` tests: `python3 -W ignore -m unittest discover -s tests -v` | — |
| `provenance/` | dependency provenance / integrity / risk report and its checker | — |
| `inputs/spine-neck-source.md` | the source section supplied by the user | user |

## Experiments (what varies / what is fixed)
| | Varied | Held fixed | Co-varies |
|---|---|---|---|
| A | tortuosity 1–3, so arc length | endpoint separation 0.8 µm, uniform 100 nm diameter, head, dendrite, ρ, Rm, Cm, D, stimulus | neck length, membrane area, volume |
| B (negative control) | centre-line shape | arc length 1.2 µm, 100 nm cross-section, everything else | endpoint separation, tortuosity |
| C | Gaussian constriction depth, width, position | arc length 1.2 µm, tortuosity 1.5, everything else | neck volume and area (slightly) |

## Scope
All dimensions are hypothetical; ρ = 1.5 Ω·m, 0.8 µm, tortuosity 1.5 and 100 nm are the source's illustrative assumptions. No measurements were
taken from the cited papers (Araya et al. 2006, https://pmc.ncbi.nlm.nih.gov/articles/PMC1693855/ ; Tønnesen et al. 2014,
https://www.nature.com/articles/nn.3682), which were not opened. The model is passive and linear with no channels, buffers, pumps or 3-D field
solve; the curvature correction in experiment B is an analytical estimate. Nothing here supports a disease-specific conclusion.
