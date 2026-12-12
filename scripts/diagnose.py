import argparse
import numpy as np
import torch
from environment.pokegym_wrapper import PokeGymWrapper
from environment.wrappers.metrics_wrapper import MetricsWrapper
from models.ajepa_model.policy import AJEPAPolicy

ACTION_NAMES = ["Down", "Left", "Right", "Up", "A", "B", "Start", "Select"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    policy = AJEPAPolicy(
        in_channels=cfg["in_channels"],
        latent_dim=cfg["latent_dim"],
        num_actions=cfg["num_actions"],
        action_embed_dim=cfg["action_embed_dim"],
        predictor_hidden_dim=cfg["predictor_hidden_dim"],
        lstm_hidden_size=cfg["lstm_hidden_size"],
        ema_decay=cfg["ema_decay"],
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()

    env = MetricsWrapper(PokeGymWrapper(rom_path=cfg["rom_path"], headless=not args.render))
    obs, _ = env.reset(seed=cfg["seed"])
    lstm_state = policy.get_initial_lstm_state(1, device)

    action_counts = np.zeros(cfg["num_actions"], dtype=np.int64)
    entropies = []
    last_metrics = {}

    with torch.no_grad():
        for _ in range(args.steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            action, _, entropy, _, lstm_state = policy.get_action_and_value(obs_t, lstm_state)
            act = int(action.item())
            action_counts[act] += 1
            entropies.append(float(entropy.item()))

            obs, _, terminated, truncated, info = env.step(act)
            if "metrics" in info:
                last_metrics = info["metrics"]
            if terminated or truncated:
                obs, _ = env.reset()
                lstm_state = policy.get_initial_lstm_state(1, device)

    env.close()
    probs = action_counts / args.steps
    print(f"\nCheckpoint: {args.ckpt} ({args.steps} steps)")
    print(f"Mean Policy Entropy: {np.mean(entropies):.4f} (max uniform = {np.log(8):.4f})")
    print(f"Visited Coords: {last_metrics.get('visited_coords')} | Map: {last_metrics.get('map_name')}")
    print("Action Distribution:")
    for name, p in zip(ACTION_NAMES, probs):
        print(f"  {name:>6}: {p * 100:5.1f}%")