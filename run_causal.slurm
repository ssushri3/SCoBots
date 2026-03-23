#!/bin/bash
#SBATCH --job-name=craftax_causal
#SBATCH --gpus-per-node=1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

CONFIG=${CONFIG:-scobots_full}
SEED=${SEED:-0}
N_EPISODES=${N_EPISODES:-50}
MODEL_PATH=models/craftax/${CONFIG}/ppo_seed${SEED}.zip

echo "Config: $CONFIG  Seed: $SEED  Model: $MODEL_PATH"

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

source /nethome/ssushri3/miniconda3/etc/profile.d/conda.sh
conda activate craftax
export PYTHONPATH=/coc/flash7/scratch/ssushri3/scobots_project/SCoBots:$PYTHONPATH
cd /coc/flash7/scratch/ssushri3/scobots_project/SCoBots
mkdir -p logs/causal

/nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/eval_causal.py \
    --model $MODEL_PATH \
    --config $CONFIG \
    --seed $SEED \
    --n_episodes $N_EPISODES \
    --output_dir logs/causal

echo "Done: $(date)"
