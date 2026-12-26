#!/usr/bin/env bash
# One-command reproduction:  bash reproduce.sh
# Runs with a scrubbed environment (no inherited variables, so no credentials) and,
# where the kernel allows it, inside a network namespace with no route out.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [ "${SPINE_INNER:-0}" != "1" ]; then
  mkdir -p results
  CLEAN=(env -i SPINE_INNER=1 H01_REMEASURE="${H01_REMEASURE:-0}" HOME="$HOME" PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" LANG=C.UTF-8
         OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg)
  if unshare -rn true 2>/dev/null; then
    echo "isolation: scrubbed env + private network namespace (loopback only)" | tee results/reproduce_log.txt
    "${CLEAN[@]}" unshare -rn bash -c 'ip link set lo up 2>/dev/null || true; exec bash "$0"' "$0" 2>&1 | tee -a results/reproduce_log.txt
  else
    echo "isolation: scrubbed env only (unshare unavailable; NETWORK NOT BLOCKED)" | tee results/reproduce_log.txt
    "${CLEAN[@]}" bash "$0" 2>&1 | tee -a results/reproduce_log.txt
  fi
  exit "${PIPESTATUS[0]}"
fi
export MPLCONFIGDIR="$(mktemp -d)" JUPYTER_RUNTIME_DIR="$(mktemp -d)" IPYTHONDIR="$(mktemp -d)"
step() { echo; echo "=== $* ==="; }
step "1/7 static environment report (results/environment.json)"
python3 provenance/check_env.py results/environment.json
step "2/7 companion script -> results/script"
rm -rf results/script results/notebook results/h01_remeasure.json
python3 spine_neck.py run --out results/script
python3 -W ignore spine_biophys.py run --out results/script/biophys
python3 -W ignore h01_model.py run --data h01_data --out results/script/h01   # offline: uses the bundled H01 cutout measurements
python3 -W ignore geom_decomp.py run --data h01_data --out results/script/decomp --phantoms results/script/h01/phantoms.csv
python3 -W ignore h01_model.py run --data microns_data --out results/script/microns   # offline: uses the bundled MICrONS neck measurements
python3 -W ignore geom_decomp.py run --data microns_data --out results/script/microns_decomp --phantoms results/script/microns/phantoms.csv
python3 -W ignore compare_datasets.py run --a h01_data --b microns_data --out results/script/compare
python3 -W ignore arbor_model.py run --arbors arbor_data --out results/script/arbor   # offline: uses the bundled Allen Cell Types SWC reconstructions
python3 -W ignore spine_density.py run --out results/script/density   # offline: uses the bundled per-stretch spine counts; re-runs the synthetic validation
step "3/7 build and execute notebook -> results/notebook (clean kernel, top to bottom)"
python3 build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=4800 --ExecutePreprocessor.kernel_name=python3 spine_neck_tortuosity.ipynb
step "4/7 static HTML export -> export/spine_neck_tortuosity.html"
mkdir -p export
jupyter nbconvert --to html --output-dir export spine_neck_tortuosity.ipynb
step "5/7 tests -> results/tests_log.txt"
set +e
python3 -W ignore -m unittest discover -s tests -v > results/tests_log.txt 2>&1; TEST_RC=$?
set -e
tail -4 results/tests_log.txt
step "6/7 replay saved traces -> results/replay_log.txt"
{ for w in script notebook; do python3 spine_neck.py replay results/$w/trace_baseline.json; python3 -W ignore spine_biophys.py replay results/$w/biophys/trace_biophys.json; done; } | tee results/replay_log.txt
if [ "$H01_REMEASURE" = "1" ]; then
  step "optional: re-measure all bundled H01 cutouts from the voxels (about 25 min) -> results/h01_remeasure.json"
  python3 -W ignore h01_model.py remeasure --data h01_data | tee results/h01_remeasure.json
fi
step "7/7 checksums -> SHA256SUMS (H01 cutouts are listed separately in h01_data/CUTOUTS.sha256)"
find . -type f -not -path './.git/*' -not -path './dist/*' -not -path './h01_data/cutouts/*' -not -path './microns_data/cutouts/*' -not -path './microns_data/stretches/*' -not -name SHA256SUMS -not -name reproduce_log.txt -not -name tests_log.txt -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
python3 - <<'PY'
import json, sys
bad = 0
for w in ("script", "notebook", "script/biophys", "notebook/biophys", "script/h01", "notebook/h01", "script/decomp", "notebook/decomp", "script/microns", "notebook/microns", "script/microns_decomp", "notebook/microns_decomp", "script/compare", "notebook/compare", "script/arbor", "notebook/arbor", "script/density", "notebook/density"):
    m = json.load(open(f"results/{w}/meta.json")); bad = bad or m['n_failed_checks']; print(f"{w:16s}: {m['n_checks'] - m['n_failed_checks']}/{m['n_checks']} validation checks passed, {m.get('total_s', m.get('wall_s')):.1f} s")
sys.exit(1 if bad else 0)
PY
echo "tests exit code: $TEST_RC"
[ "$TEST_RC" = 0 ] && echo "REPRODUCTION OK" || { echo "REPRODUCTION FAILED (tests)"; exit 1; }
