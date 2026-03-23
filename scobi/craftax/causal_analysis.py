"""
causal_analysis.py

Phase-conditioned causal influence analysis for SCoBots-Craftax.

Implements:
    CI(k | phase p) = mean over states in phase p of
                      KL( π(·|Φ(s)) || π(·|Φ_{k→mean_k_p}(s)) )

Usage:
    1. Collect trajectory logs during evaluation using TrajectoryLogger
    2. Load a trained SB3 PPO model
    3. Run compute_ci_heatmap() to get the CI matrix
    4. Run plot_ci_heatmap() to produce the paper figure

Run with:
    /nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/causal_analysis.py \
        --model path/to/best_model.zip \
        --config scobots_full \
        --seed 0 \
        --n_episodes 50 \
        --output ci_heatmap_scobots_full.png
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict
from stable_baselines3 import PPO

from scobi.craftax.feature_env import CraftaxFeatureEnv


# ---------------------------------------------------------------------------
# Phase definition
# ---------------------------------------------------------------------------
# Phases are defined by number of achievements unlocked.
# Craftax info["achievements"] is a boolean array of length 22 (Classic).
# We use the sum as the phase indicator.

PHASES = {
    "early":  (0,  4),   # 0–4 achievements unlocked
    "mid":    (5, 14),   # 5–14
    "late":   (15, 100), # 15+
}

PHASE_NAMES = ["early", "mid", "late"]


def get_phase(n_achievements):
    for name, (lo, hi) in PHASES.items():
        if lo <= n_achievements <= hi:
            return name
    return "late"


# ---------------------------------------------------------------------------
# Trajectory logger
# ---------------------------------------------------------------------------

class TrajectoryLogger:
    """
    Collects (concept_vector, action_probs, n_achievements) tuples
    during evaluation rollouts.

    Usage:
        logger = TrajectoryLogger(concept_labels)
        # inside rollout loop:
        logger.log(obs, action_probs, info)
        # after rollout:
        data = logger.get_data()
    """

    def __init__(self, concept_labels):
        self.concept_labels = concept_labels
        self.n_concepts = len(concept_labels)
        self.reset()

    def reset(self):
        self.observations  = []   # list of np.array (n_concepts,)
        self.action_probs  = []   # list of np.array (n_actions,)
        self.n_achievements = []  # list of int
        self.phases        = []   # list of str

    def log(self, obs, action_probs, info):
        """
        obs          : np.array (n_concepts,)  – concept vector Φ(s)
        action_probs : np.array (n_actions,)   – π(·|Φ(s)), softmax output
        info         : dict from env.step()    – must contain 'achievements'
        """
        n_ach = int(np.array(info.get("achievements", np.zeros(22))).sum())
        self.observations.append(obs.copy())
        self.action_probs.append(action_probs.copy())
        self.n_achievements.append(n_ach)
        self.phases.append(get_phase(n_ach))

    def get_data(self):
        return {
            "observations":   np.stack(self.observations, axis=0),
            "action_probs":   np.stack(self.action_probs,  axis=0),
            "n_achievements": np.array(self.n_achievements),
            "phases":         self.phases,
        }

    def n_states_per_phase(self):
        counts = defaultdict(int)
        for p in self.phases:
            counts[p] += 1
        return dict(counts)


# ---------------------------------------------------------------------------
# KL divergence (numerically stable)
# ---------------------------------------------------------------------------

def kl_divergence_batch(p, q, eps=1e-8):
    """
    KL(p || q) for batches of distributions.
    p, q : np.array (N, n_actions)
    Returns : np.array (N,)
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * np.log(p / q), axis=1)


# ---------------------------------------------------------------------------
# Causal influence computation
# ---------------------------------------------------------------------------

def get_action_probs(model, obs_batch):
    """
    Query SB3 PPO policy to get action probability distributions.

    obs_batch : np.array (N, n_concepts)
    Returns   : np.array (N, n_actions)
    """
    import torch
    obs_tensor = torch.FloatTensor(obs_batch).to(model.device)

    with torch.no_grad():
        # SB3 policy forward pass
        features   = model.policy.extract_features(obs_tensor,
                        model.policy.features_extractor)
        latent_pi, _ = model.policy.mlp_extractor(features)
        logits     = model.policy.action_net(latent_pi)
        probs      = torch.softmax(logits, dim=-1).cpu().numpy()

    return probs


def compute_concept_baseline(observations, phase_mask):
    """
    Compute per-concept mean within a phase.
    This is used as the perturbation baseline (instead of zero)
    to keep perturbed values within the training distribution.

    observations : np.array (N, n_concepts)
    phase_mask   : np.array (N,) bool
    Returns      : np.array (n_concepts,)
    """
    phase_obs = observations[phase_mask]
    if len(phase_obs) == 0:
        return np.zeros(observations.shape[1])
    return phase_obs.mean(axis=0)


def compute_ci_for_phase(model, observations, action_probs, phase_mask,
                          baseline, batch_size=256):
    """
    Compute CI(k | phase) for all concepts k.

    Returns np.array (n_concepts,) of CI scores.
    """
    n_concepts = observations.shape[1]
    phase_obs  = observations[phase_mask]
    phase_probs = action_probs[phase_mask]

    if len(phase_obs) == 0:
        return np.zeros(n_concepts)

    ci_scores = np.zeros(n_concepts)

    for k in range(n_concepts):
        # Build perturbed observation batch
        perturbed = phase_obs.copy()
        perturbed[:, k] = baseline[k]

        # Get perturbed action probabilities in batches
        perturbed_probs = []
        for i in range(0, len(perturbed), batch_size):
            batch = perturbed[i: i + batch_size]
            perturbed_probs.append(get_action_probs(model, batch))
        perturbed_probs = np.concatenate(perturbed_probs, axis=0)

        # KL(original || perturbed) per state, then mean
        kl = kl_divergence_batch(phase_probs, perturbed_probs)
        ci_scores[k] = kl.mean()

    return ci_scores


def compute_ci_heatmap(model, data, concept_labels):
    """
    Compute the full CI heatmap: (n_concepts, n_phases).

    Returns dict with:
        ci_matrix  : np.array (n_concepts, n_phases)
        phase_counts: dict of phase -> n_states
        concept_labels: list of str
    """
    observations = data["observations"]
    action_probs = data["action_probs"]
    phases       = data["phases"]

    phase_array = np.array(phases)
    ci_matrix   = np.zeros((len(concept_labels), len(PHASE_NAMES)))

    for j, phase_name in enumerate(PHASE_NAMES):
        phase_mask = phase_array == phase_name
        n_states   = phase_mask.sum()
        print(f"  Phase '{phase_name}': {n_states} states")

        if n_states < 10:
            print(f"  [WARN] Too few states in phase '{phase_name}' – skipping")
            continue

        baseline   = compute_concept_baseline(observations, phase_mask)
        ci_scores  = compute_ci_for_phase(model, observations, action_probs,
                                           phase_mask, baseline)
        ci_matrix[:, j] = ci_scores

    phase_counts = {p: int((phase_array == p).sum()) for p in PHASE_NAMES}

    return {
        "ci_matrix":     ci_matrix,
        "phase_counts":  phase_counts,
        "concept_labels": concept_labels,
    }


# ---------------------------------------------------------------------------
# Heatmap plot
# ---------------------------------------------------------------------------

def plot_ci_heatmap(ci_result, output_path, top_k=30, figsize=(14, 10)):
    """
    Produce the paper figure: CI heatmap with concepts on y-axis
    and phases on x-axis.

    top_k : only show the top_k concepts by max CI across phases.
             Set to None to show all.
    """
    ci_matrix     = ci_result["ci_matrix"]
    concept_labels = ci_result["concept_labels"]
    phase_counts  = ci_result["phase_counts"]
    n_concepts    = len(concept_labels)

    # Select top-k concepts by maximum CI across any phase
    if top_k is not None and top_k < n_concepts:
        max_ci = ci_matrix.max(axis=1)
        top_idx = np.argsort(max_ci)[::-1][:top_k]
        ci_plot  = ci_matrix[top_idx]
        labels_plot = [concept_labels[i] for i in top_idx]
    else:
        ci_plot     = ci_matrix
        labels_plot = concept_labels

    # Normalize per-phase for visual clarity
    # (each column normalized to [0,1] so phases are comparable)
    col_max = ci_plot.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    ci_norm = ci_plot / col_max

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(ci_norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    # Axes
    phase_labels = [
        f"{p}\n(n={phase_counts.get(p, 0)})" for p in PHASE_NAMES
    ]
    ax.set_xticks(range(len(PHASE_NAMES)))
    ax.set_xticklabels(phase_labels, fontsize=11)
    ax.set_yticks(range(len(labels_plot)))
    ax.set_yticklabels(labels_plot, fontsize=8)

    # Color groups by concept family
    family_colors = {
        "player":   "#2196F3",
        "env":      "#9C27B0",
        "res":      "#4CAF50",
        "inventory":"#FF9800",
        "precond":  "#F44336",
        "zombie":   "#795548",
        "skeleton": "#607D8B",
        "cow":      "#8BC34A",
        "arrow":    "#FF5722",
        "survival": "#E91E63",
    }
    for i, label in enumerate(labels_plot):
        family = label.split(".")[0]
        color  = family_colors.get(family, "#000000")
        ax.get_yticklabels()[i].set_color(color)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Normalized causal influence CI(k|phase)", fontsize=10)

    ax.set_title(
        "Phase-conditioned causal influence of concept bottleneck features\n"
        "Rows = concepts, Columns = game phases, Color = normalized CI(k|phase)",
        fontsize=12, pad=12
    )
    ax.set_xlabel("Game phase (partitioned by achievements unlocked)", fontsize=11)
    ax.set_ylabel("Concept", fontsize=11)

    # Add concept family legend
    legend_elements = [
        plt.Line2D([0], [0], color=c, linewidth=4, label=f)
        for f, c in family_colors.items()
        if any(l.startswith(f) for l in labels_plot)
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              bbox_to_anchor=(1.15, 1), fontsize=8, title="Concept family")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved heatmap to {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Evaluation rollout
# ---------------------------------------------------------------------------

def collect_trajectory(model, env, n_episodes=50):
    """
    Run n_episodes evaluation episodes and collect trajectory data.
    Returns a TrajectoryLogger with all data.
    """
    logger = TrajectoryLogger(env.concept_labels)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done   = False
        ep_steps = 0
        ep_ach   = 0

        while not done:
            # Get action probabilities from policy
            import torch
            obs_tensor = torch.FloatTensor(obs[None]).to(model.device)
            with torch.no_grad():
                features  = model.policy.extract_features(obs_tensor,
                               model.policy.features_extractor)
                latent_pi, _ = model.policy.mlp_extractor(features)
                logits    = model.policy.action_net(latent_pi)
                probs     = torch.softmax(logits, dim=-1).cpu().numpy()[0]

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)

            logger.log(obs, probs, info)
            ep_steps += 1
            ep_ach = int(np.array(info.get("achievements",
                                           np.zeros(22))).sum())

        print(f"  Episode {ep+1}/{n_episodes}: "
              f"{ep_steps} steps, {ep_ach} achievements, "
              f"phase counts so far: {logger.n_states_per_phase()}")

    return logger


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      required=True,
                        help="Path to SB3 PPO best_model.zip")
    parser.add_argument("--config",     default="scobots_full",
                        help="Feature config used during training")
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument("--n_episodes", type=int, default=50,
                        help="Number of evaluation episodes to collect")
    parser.add_argument("--top_k",      type=int, default=30,
                        help="Show only top-k concepts by max CI")
    parser.add_argument("--output",     default="ci_heatmap.png",
                        help="Output path for heatmap figure")
    args = parser.parse_args()

    print(f"Loading environment: config={args.config}, seed={args.seed}")
    env   = CraftaxFeatureEnv(feature_config=args.config, seed=args.seed)

    print(f"Loading model: {args.model}")
    model = PPO.load(args.model, env=env)

    print(f"Collecting {args.n_episodes} evaluation episodes...")
    logger = collect_trajectory(model, env, n_episodes=args.n_episodes)
    data   = logger.get_data()

    print(f"\nTotal states collected: {len(data['phases'])}")
    print(f"Phase distribution: {logger.n_states_per_phase()}")

    print("\nComputing CI heatmap...")
    ci_result = compute_ci_heatmap(model, data, env.concept_labels)

    print("\nGenerating figure...")
    plot_ci_heatmap(ci_result, args.output, top_k=args.top_k)

    # Save raw CI matrix for further analysis
    np_out = args.output.replace(".png", "_matrix.npz")
    np.savez(np_out,
             ci_matrix=ci_result["ci_matrix"],
             concept_labels=np.array(ci_result["concept_labels"]),
             phase_names=np.array(PHASE_NAMES),
             phase_counts=np.array([ci_result["phase_counts"].get(p, 0)
                                    for p in PHASE_NAMES]))
    print(f"Saved raw CI matrix to {np_out}")
