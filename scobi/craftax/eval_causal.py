"""
eval_causal.py

Causal evaluation pipeline for SCoBots-Craftax.
Run this after training completes on a saved checkpoint.

Usage:
    python scobi/craftax/eval_causal.py \
        --model models/craftax/scobots_full/ppo_seed0.zip \
        --config scobots_full \
        --seed 0 \
        --n_episodes 50 \
        --output_dir logs/causal
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from stable_baselines3 import PPO
from scobi.craftax.feature_env import CraftaxFeatureEnv
from scobi.craftax.causal_analysis import (
    TrajectoryLogger,
    collect_trajectory,
    compute_ci_heatmap,
    plot_ci_heatmap,
)


def run_causal_eval(model_path, config, seed, n_episodes=50, output_dir="logs/causal"):
    """
    Full causal evaluation pipeline.
    Call this after training completes on a saved checkpoint.

    model_path : path to saved .zip model
    config     : feature config string used during training
    seed       : int
    n_episodes : how many eval episodes to collect (50 is enough for a clean heatmap)
    output_dir : where to save outputs
    """
    os.makedirs(output_dir, exist_ok=True)

    env   = CraftaxFeatureEnv(feature_config=config, seed=seed)
    model = PPO.load(model_path, env=env)

    print(f"Running {n_episodes} evaluation episodes for causal analysis...")
    logger = collect_trajectory(model, env, n_episodes=n_episodes)
    data   = logger.get_data()

    print(f"States per phase: {logger.n_states_per_phase()}")

    # If late phase has fewer than 10 states, the agent rarely reaches mid-game.
    # This is itself a finding for RQ2 – the agent is stuck in early phase.
    phase_counts = logger.n_states_per_phase()
    if phase_counts.get("late", 0) < 10:
        print("[NOTE] Agent rarely reaches late phase – "
              "this is a finding: concept bottleneck may be blocking progression")

    ci_result = compute_ci_heatmap(model, data, env.concept_labels)

    tag = f"{config}_seed{seed}"
    plot_ci_heatmap(
        ci_result,
        output_path=os.path.join(output_dir, f"ci_heatmap_{tag}.png"),
        top_k=30,
    )

    # Save raw matrix
    np.savez(
        os.path.join(output_dir, f"ci_matrix_{tag}.npz"),
        ci_matrix=ci_result["ci_matrix"],
        concept_labels=np.array(ci_result["concept_labels"]),
        phase_counts=np.array([phase_counts.get(p, 0)
                               for p in ["early", "mid", "late"]]),
    )

    return ci_result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      required=True)
    parser.add_argument("--config",     default="scobots_full")
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--output_dir", default="logs/causal")
    args = parser.parse_args()

    run_causal_eval(
        model_path=args.model,
        config=args.config,
        seed=args.seed,
        n_episodes=args.n_episodes,
        output_dir=args.output_dir,
    )
