"""
test_features.py

Run with:
    /nethome/ssushri3/miniconda3/envs/craftax/bin/python scobi/craftax/test_features.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import jax
import numpy as np

from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv,
    get_map_obs_shape,
    get_inventory_obs_shape,
)
from scobi.craftax.craftax_parser import CraftaxParser
from scobi.craftax.features import (
    build_feature_vector_with_labels,
    build_feature_vector,
    get_concept_labels,
)

env    = CraftaxClassicSymbolicEnv()
parser = CraftaxParser(get_map_obs_shape(), get_inventory_obs_shape())

key        = jax.random.PRNGKey(0)
key, sub   = jax.random.split(key)
obs, state = env.reset(sub)
parsed     = parser.parse(obs, state)

CONFIGS = ["scobots_pruned", "scobots_full", "medium", "large"]

print("--- Per-config checks ---\n")
dims = {}

for config in CONFIGS:
    feats, labels = build_feature_vector_with_labels(parsed, config)

    # lengths match
    assert len(feats) == len(labels), (
        f"{config}: {len(feats)} feats vs {len(labels)} labels"
    )

    # no NaN or Inf
    assert not np.any(np.isnan(feats)),  f"{config}: NaN detected in features"
    assert not np.any(np.isinf(feats)),  f"{config}: Inf detected in features"

    # reasonable value range
    assert feats.min() >= -30.0, (
        f"{config}: unexpectedly low value {feats.min():.3f} "
        f"at index {np.argmin(feats)} label={labels[np.argmin(feats)]}"
    )
    assert feats.max() <= 30.0, (
        f"{config}: unexpectedly high value {feats.max():.3f} "
        f"at index {np.argmax(feats)} label={labels[np.argmax(feats)]}"
    )

    # labels are unique
    dupes = [l for l in labels if labels.count(l) > 1]
    assert len(dupes) == 0, f"{config}: duplicate labels: {list(set(dupes))}"

    # dtype
    assert feats.dtype == np.float32, f"{config}: dtype is {feats.dtype}, expected float32"

    dims[config] = len(feats)
    print(f"  {config:<20} dim={len(feats):4d}  "
          f"min={feats.min():+.3f}  max={feats.max():+.3f}  "
          f"NaN=False  Inf=False  labels_unique=True")

# configs should be strictly increasing in size
config_list = ["scobots_pruned", "scobots_full", "medium", "large"]
for i in range(len(config_list) - 1):
    a, b = config_list[i], config_list[i+1]
    assert dims[a] < dims[b], (
        f"Expected {a} ({dims[a]}) < {b} ({dims[b]}) but sizes are not increasing"
    )
print("\nConfig dims strictly increasing: OK")

# ------------------------------------------------------------------
# Per-label value inspection for one config
# ------------------------------------------------------------------
print("\n--- Label/value sample for scobots_full ---\n")
feats, labels = build_feature_vector_with_labels(parsed, "scobots_full")
for i, (l, v) in enumerate(zip(labels, feats)):
    flag = "  *** OUT OF RANGE ***" if abs(v) > 10 else ""
    print(f"  [{i:3d}] {l:<50s} = {v:+.4f}{flag}")

# ------------------------------------------------------------------
# get_concept_labels (no live state needed)
# ------------------------------------------------------------------
print("\n--- get_concept_labels (dummy state) ---\n")
for config in CONFIGS:
    labels = get_concept_labels(config)
    assert len(labels) > 0, f"{config}: empty labels from get_concept_labels"
    print(f"  {config:<20} {len(labels)} labels  first={labels[0]}  last={labels[-1]}")

# ------------------------------------------------------------------
# Consistency: get_concept_labels dim matches build dim
# ------------------------------------------------------------------
for config in CONFIGS:
    dummy_labels = get_concept_labels(config)
    assert len(dummy_labels) == dims[config], (
        f"{config}: get_concept_labels returns {len(dummy_labels)} "
        f"but build returns {dims[config]}"
    )
print("\nLabel count consistent between dummy and live state: OK")

# ------------------------------------------------------------------
# Check exists flags activate correctly
# ------------------------------------------------------------------
print("\n--- Exists flag checks ---")
feats, labels = build_feature_vector_with_labels(parsed, "scobots_full")

exists_indices = [i for i, l in enumerate(labels) if l.endswith(".exists")]
print(f"  Found {len(exists_indices)} exists flags")
for i in exists_indices:
    v = feats[i]
    assert v in (0.0, 1.0), (
        f"Exists flag {labels[i]} has non-binary value {v}"
    )
    status = "present" if v == 1.0 else "absent"
    print(f"  [{i:3d}] {labels[i]:<45s} = {v:.0f}  ({status})")
print("All exists flags are binary: OK")

# ------------------------------------------------------------------
# Survival urgency sanity
# ------------------------------------------------------------------
print("\n--- Survival urgency sanity ---")
for l, v in zip(labels, feats):
    if "urgency" in l or "critical" in l or "needs_sleep" in l:
        assert 0.0 <= v <= 1.0, f"{l} = {v} is outside [0,1]"
        print(f"  {l:<45s} = {v:.4f}")
print("Survival urgency values in [0,1]: OK")

print("\nAll features tests passed.")
