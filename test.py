'''
import torch
import torch.nn as nn
from models.ajepa_model.policy import AJEPAPolicy

obs = torch.randint(0, 256, (2, 72, 80, 4), dtype=torch.uint8)

model = AJEPAPolicy()
state = model.get_initial_lstm_state(2, obs.device)
model.get_action_and_value(obs, state)
model.compute_jepa_latents(obs, torch.tensor([0, 1]), obs)

print(sum(p.numel() for p in model.parameters() if p.requires_grad))

from environment.pokegym_wrapper import PokeGymWrapper

if __name__ == "__main__":
    env = PokeGymWrapper()
    obs, info = env.reset()
    print("shape: ", obs.shape, "dtype: ", obs.dtype)
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated: obs, info = env.reset()
    print("obs.shape: ", obs.shape, "reward: ", reward)
    env.close()
'''
from environment.pokegym_wrapper import PokeGymWrapper
from environment.wrappers.metrics_wrapper import MetricsWrapper

if __name__ == "__main__":
    env = MetricsWrapper(PokeGymWrapper())
    obs, info = env.reset()
    print("reset:", obs.shape, obs.dtype)

    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, info = env.reset()

    print("step:", obs.shape, "reward:", reward)
    print("metrics:", info.get("metrics"))
    env.close()