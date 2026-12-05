#!/bin/bash
# End-to-end check on small synthetic data (seconds, no cluster data needed). Run from the project folder:
#   bash tests/run_synthetic_test.sh
# Uses a test-only stand-in for h5py (tests/shim) that reads the pickled synthetic files.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
python tests/make_synth.py "$T/root"
export PYTHONPATH="$PWD/tests/shim" BENCH_OUT="$T/out" SEAAD_PREP_DIR="$T/root/ad_trajectory/prepared" \
       PROGVI_OUT="$T/root/progvi_v2_1" ROSMAP_OUT="$T/root/rosmap_progvi"
for d in seaad rosmap; do for c in glut gaba nonneuronal; do python 01_pseudobulk.py --dataset $d --cls $c | tail -1; done; done
python 02_tests.py | tail -15
python 03_evaluate.py --ref ref_stagescore | head -14
echo "synthetic outputs: $T/out/results/ref_stagescore"
