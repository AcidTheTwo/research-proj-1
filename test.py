import torch
import torch.nn as nn
from models.ajepa_model.policy import AJEPAPolicy

obs = torch.randint(0, 256, (2, 72, 80, 4), dtype=torch.uint8)

model = AJEPAPolicy()
state = model.get_initial_lstm_state(2, obs.device)
model.get_action_and_value(obs, state)
model.compute_jepa_latents(obs, torch.tensor([0, 1]), obs)

print(sum(p.numel() for p in model.parameters() if p.requires_grad))