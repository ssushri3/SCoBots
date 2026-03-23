#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=overcap
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00

source ~/.bashrc
conda activate craftax

cd /coc/flash7/scratch/ssushri3/scobots_project/SCoBots
export PYTHONPATH=/coc/flash7/scratch/ssushri3/scobots_project/SCoBots:$PYTHONPATH

echo "Running config=$CONFIG seed=$SEED timesteps=$TIMESTEPS"
which python
python --version
nvidia-smi || true

export CUDA_VISIBLE_DEVICES=""

/nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/train_feature_agent.py $CONFIG \
    --timesteps $TIMESTEPS \
    --seed $SEED
