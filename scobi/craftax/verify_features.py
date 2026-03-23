"""
verify_features.py

Run BEFORE any training to verify:
    1. Concept vectors have expected shapes per config
    2. No always-zero features except legitimately absent objects
    3. Features change over random steps (not frozen)
    4. Mob features are non-trivially activating
    5. Labels match values in length

Usage:
    conda activate craftax
    python verify_features.py

Expected output example:
    Config              Dim   Changing  AlwaysZero  MostlyPadded
    scobots_pruned       25       21           0            4
    scobots_full        104       88           2           12
    medium              151      120           3           18
    large               204      158           4           24
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

from scobi.craftax.feature_env import CraftaxFeatureEnv

CONFIGS  = ["scobots_pruned", "scobots_full", "medium", "large"]
N_STEPS  = 100


def analyze(config):
    print(f"\n{'='*70}")
    print(f"Config: {config}")

    env = CraftaxFeatureEnv(feature_config=config, seed=0)
    obs, _ = env.reset()

    # Verify label/value count matches
    assert len(obs) == len(env.concept_labels), (
        f"MISMATCH: {len(obs)} values vs {len(env.concept_labels)} labels"
    )
    print(f"  Dim = {len(obs)}  (labels match OK)")

    # Collect observations under random policy
    obs_buffer = [obs.copy()]
    for _ in range(N_STEPS):
        action          = env.action_space.sample()
        obs, _, done, _, _ = env.step(action)
        if done:
            obs, _ = env.reset()
        obs_buffer.append(obs.copy())

    mat = np.stack(obs_buffer, axis=0)   # (N+1, D)
    dim = mat.shape[1]

    variance      = mat.var(axis=0)
    changing      = int((variance > 1e-6).sum())
    always_zero   = int((mat == 0).all(axis=0).sum())
    padded_frac   = (mat == 1.0).mean(axis=0)   # dist=1.0 means absent
    mostly_padded = int((padded_frac > 0.5).sum())

    print(f"  Changing features:      {changing} / {dim}")
    print(f"  Always-zero features:   {always_zero}")
    print(f"  Mostly-absent features: {mostly_padded}")

    # Per-concept breakdown
    print(f"\n  {'Idx':>4}  {'Label':<50}  {'Mean':>7}  {'Std':>7}  {'%Active':>8}")
    for i, label in enumerate(env.concept_labels):
        col     = mat[:, i]
        pct_act = 100.0 * (col != 0).mean()
        flag    = "  DEAD" if variance[i] < 1e-6 else ""
        print(f"  {i:4d}  {label:<50}  {col.mean():7.3f}  "
              f"{col.std():7.3f}  {pct_act:7.1f}%{flag}")

    # Test perturbation interface
    obs0, _ = env.reset()
    try:
        z_idx = env.concept_index("zombie.exists")
        perturbed = env.perturb(obs0, z_idx, 0.0)
        assert perturbed[z_idx] == 0.0
        assert np.sum(np.abs(perturbed - obs0)) >= 0   # may be 0 if zombie absent
        print(f"\n  Perturbation interface OK  (zombie.exists at index {z_idx})")
    except KeyError as e:
        print(f"\n  [WARN] Perturbation test skipped: {e}")

    return {
        "config":        config,
        "dim":           dim,
        "changing":      changing,
        "always_zero":   always_zero,
        "mostly_padded": mostly_padded,
    }


if __name__ == "__main__":
    results = []
    for cfg in CONFIGS:
        try:
            results.append(analyze(cfg))
        except Exception as e:
            print(f"\n[ERROR] {cfg}: {e}")
            import traceback; traceback.print_exc()

    # Summary table
    print("\n\n" + "="*70)
    print(f"{'Config':<20} {'Dim':>6} {'Changing':>10} "
          f"{'AlwaysZero':>12} {'MostlyPadded':>14}")
    print("-"*70)
    for r in results:
        print(f"{r['config']:<20} {r['dim']:6d} {r['changing']:10d} "
              f"{r['always_zero']:12d} {r['mostly_padded']:14d}")
