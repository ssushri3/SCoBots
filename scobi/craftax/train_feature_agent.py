import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from scobi.craftax.feature_env import CraftaxFeatureEnv
from scobi.craftax.raw_symbolic_env import RawSymbolicEnv
from scobi.craftax.concept_configs import FEATURE_CONFIGS


def make_env(config_name):

    if config_name == "raw_symbolic":
        env = RawSymbolicEnv()
    else:
        if config_name not in FEATURE_CONFIGS:
            raise ValueError(f"Unknown config: {config_name}")
        env = CraftaxFeatureEnv(feature_config=config_name)

    return Monitor(env)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("config_name", type=str)
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    env = make_env(args.config_name)

    print(f"\n=== RUN CONFIG: {args.config_name} ===")
    print(f"Observation shape: {env.observation_space.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Seed: {args.seed}")
    print(f"Timesteps: {args.timesteps}\n")

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        device="cpu",
    )

    model.learn(
        total_timesteps=args.timesteps,
        log_interval=10
    )

    save_dir = f"models/craftax/{args.config_name}"
    os.makedirs(save_dir, exist_ok=True)

    model.save(f"{save_dir}/ppo_seed{args.seed}")