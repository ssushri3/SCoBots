#!/bin/bash
# launch_all.sh
# Submits all 25 training runs: 5 configs x 5 seeds
#
# Usage:
#   bash launch_all.sh
#
# To do a dry run (print commands without submitting):
#   bash launch_all.sh --dry-run

DRY_RUN=false
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "DRY RUN MODE - no jobs will be submitted"
fi

CONFIGS=("scobots_pruned" "scobots_full" "medium" "large" "raw_symbolic")
SEEDS=(0 1 2 3 4)
TIMESTEPS=1000000

mkdir -p logs/slurm

echo "Submitting ${#CONFIGS[@]} configs x ${#SEEDS[@]} seeds = $((${#CONFIGS[@]} * ${#SEEDS[@]})) jobs"
echo ""

for CONFIG in "${CONFIGS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        JOB_NAME="craftax_${CONFIG}_s${SEED}"

        if [[ "$DRY_RUN" == "true" ]]; then
            echo "[DRY RUN] sbatch --job-name=${JOB_NAME} --export=CONFIG=${CONFIG},SEED=${SEED},TIMESTEPS=${TIMESTEPS} run_craftax_single.slurm"
        else
            JOB_ID=$(sbatch \
                --job-name=${JOB_NAME} \
                --export=CONFIG=${CONFIG},SEED=${SEED},TIMESTEPS=${TIMESTEPS} \
                run_craftax_single.slurm | awk '{print $4}')
            echo "Submitted ${JOB_NAME} -> job ${JOB_ID}"
        fi
    done
done

echo ""
echo "Done. Monitor with: squeue -u $USER"
