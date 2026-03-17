import numpy as np
from feature_env import CraftaxFeatureEnv


configs = [
    "scobots_pruned",
    "scobots_full",
    "medium",
    "large",
]

for cfg in configs:

    print("\nTesting config:", cfg)

    env = CraftaxFeatureEnv(feature_config=cfg)

    obs = env.reset()

    print("feature dimension:", len(obs))

    for i in range(2):

        action = np.random.randint(0, 17)

        obs, reward, done, info = env.step(action)

        print("step:", i, "features:", obs)