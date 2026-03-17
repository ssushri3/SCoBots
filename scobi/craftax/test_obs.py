import jax
import jax.numpy as jnp
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnv

env = CraftaxClassicSymbolicEnv()
params = env.default_params

key = jax.random.PRNGKey(0)

obs, state = env.reset_env(key, params)

print("Initial observation:", obs[:10])

for t in range(10):

    key, action_key, step_key = jax.random.split(key, 3)

    action = jax.random.randint(action_key, (), 0, env.num_actions)

    obs, state, reward, done, info = env.step_env(
        step_key,
        state,
        action,
        params
    )

    print(f"\nStep {t}")
    print("action:", int(action))
    print("reward:", reward)
    print("obs[200:210]:", obs[200:210])
    print("obs[400:410]:", obs[400:410])
    print("obs[800:810]:", obs[800:810])