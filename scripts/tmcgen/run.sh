#!/bin/bash
#SBATCH --job-name=tmcgen
#SBATCH --gres=gpu:volta:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=4-04:00:00
#SBATCH --output=tmcgen-%j.out

# Usage: sbatch scripts/tmcgen/run.sh <config.yml> [restore_from.pt]
#
# Runs TMCgen's own scripts/run/score.py (training, or inference when the config
# has n_epochs: 0) from external/TMCgen in the tmcgen conda env. A config with
# use_distributed: true (their Zenodo training config) is launched with torchrun
# on n_gpus GPUs, which is how their score.py expects distributed runs to start.
# Training goes through scripts/tmcgen/score_resumable.py (their score.py with a
# training loop that resumes from <log_dir>/<experiment>/resume.pt), so a
# requeued job continues where it stopped.
#
# Their code reads the heat-kernel tables (.so3_*.npy, ...) and
# data/raw/bl_lookup.csv relative to the working directory, so the job runs in
# a scratch directory under outputs/tmcgen_work that links to them.
# The second argument fills the config's restore_from, which the config would
# otherwise override if given on the command line.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config.yml> [restore_from.pt]"
  exit 2
fi
CONFIG="$(realpath "$1")"
RESTORE="${2:+$(realpath "$2")}"

REPO_ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" rev-parse --show-toplevel)"
TMCGEN="$REPO_ROOT/external/TMCgen"
KERNELS="${TMCGEN_KERNELS:-/home/gridsan/jtoney/step-up-data/tmcgen/zenodo/Zenodo/kernels}"
PYTHON="${TMCGEN_PYTHON:-/home/gridsan/jtoney/.conda/envs/tmcgen/bin/python}"

WORK="$REPO_ROOT/outputs/tmcgen_work/${SLURM_JOB_ID:-local-$$}"
mkdir -p "$WORK/data/raw"
for f in "$KERNELS"/.*.npy; do ln -sf "$f" "$WORK/"; done
ln -sf "$TMCGEN/data/raw/bl_lookup.csv" "$WORK/data/raw/bl_lookup.csv"
ln -sf "$TMCGEN/data/atomic_features_standard.csv" "$WORK/data/atomic_features_standard.csv"

if [[ -n "$RESTORE" ]]; then
  sed "s|^restore_from:.*|restore_from: $RESTORE|" "$CONFIG" > "$WORK/config.yml"
  # score.py loads the model's own config_train.yml from beside the checkpoint.
  test -f "$(dirname "$RESTORE")/config_train.yml"
else
  cp "$CONFIG" "$WORK/config.yml"
fi

# TMCGEN_STAGE="preprocessed_gt" (or any space-separated processed/tmqmg
# subdirectories) copies those graphs to node-local disk first. Their loader
# reads one file per sample, and uncached reads from the shared filesystem took
# ~0.4 s of each ~1.1 s training step.
if [[ -n "${TMCGEN_STAGE:-}" ]]; then
  SRC_DATA="$(sed -n 's/^data_dir: *//p' "$WORK/config.yml")"
  LOCAL="${TMPDIR:-/tmp}/tmcgen_data"
  mkdir -p "$LOCAL"
  cp -r "$SRC_DATA/raw" "$LOCAL/"
  for sub in $TMCGEN_STAGE; do
    mkdir -p "$LOCAL/processed/tmqmg/$sub"
    (cd "$SRC_DATA/processed/tmqmg/$sub" && ls -f | grep '\.pt$' \
      | xargs -P 16 -n 500 cp -t "$LOCAL/processed/tmqmg/$sub/")
    echo "staged $(ls -f "$LOCAL/processed/tmqmg/$sub" | grep -c '\.pt$') graphs from $sub"
  done
  sed -i "s|^data_dir:.*|data_dir: $LOCAL|" "$WORK/config.yml"
fi

cd "$WORK"
export PYTHONPATH="$TMCGEN${PYTHONPATH:+:$PYTHONPATH}"
SCORE="$TMCGEN/scripts/run/score.py"
if ! grep -q "^n_epochs: 0" "$WORK/config.yml"; then
  SCORE="$REPO_ROOT/scripts/tmcgen/score_resumable.py"
fi
if grep -q "^use_distributed: true" "$WORK/config.yml"; then
  NGPUS="$(sed -n 's/^n_gpus: *//p' "$WORK/config.yml")"
  "$(dirname "$PYTHON")/torchrun" --standalone --nproc_per_node="$NGPUS" --tee 3 \
    "$SCORE" --config "$WORK/config.yml"
else
  "$PYTHON" -u "$SCORE" --config "$WORK/config.yml"
fi
