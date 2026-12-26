#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# Runs one line of a run list per array task:
#   sbatch --array=1-96 scripts/slurm_array.sh results/tuning/ppo_miniarc/stage1.txt
set -euo pipefail
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
if [[ -z $line ]]; then
  echo "$1 has no line ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
read -ra args <<< "$line"
pixi run python run_experiment.py "${args[@]}"
