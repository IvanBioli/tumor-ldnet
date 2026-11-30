#!/usr/bin/env bash
# Template: run one pipeline stage as a SLURM job on one GPU.
#
#   sbatch scripts/slurm_template.sh <config.yaml> <stage> [stage options]
#   e.g. sbatch scripts/slurm_template.sh configs/fkpp2d.yaml nuts --target caseA
#        sbatch --array=0-9 scripts/slurm_template.sh configs/fkpp2d.yaml \
#            calibrate fit --omega 0.2 --shard '${SLURM_ARRAY_TASK_ID}/10'
#
# Adapt the #SBATCH lines (partition, account, time, memory) to your cluster,
# and the environment activation below.
#SBATCH --job-name=tumor-ldnet
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

source .venv/bin/activate                 # the environment of the README
export TUMOR_LDNET_DATA=${TUMOR_LDNET_DATA:?set TUMOR_LDNET_DATA}
export TUMOR_LDNET_RUNS=${TUMOR_LDNET_RUNS:?set TUMOR_LDNET_RUNS}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}

config=$1
stage=$2
shift 2
args=()
for a in "$@"; do args+=("$(eval echo "$a")"); done   # expands ${SLURM_ARRAY_TASK_ID}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
tumor-ldnet "$stage" -c "$config" "${args[@]}"
