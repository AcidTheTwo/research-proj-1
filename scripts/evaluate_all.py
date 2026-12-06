import csv
import time
from pathlib import Path
import numpy as np
import torch
from environment.pokegym_wrapper import PokeGymWrapper
from environment.wrappers.metrics_wrapper import MetricsWrapper
from models.ajepa_model.policy import AJEPAPolicy

PUFFERAI_BENCHMARKS = {
    "brock_defeated": "9.6M",
    "misty_defeated": "35M",
    "bill_saved": "53M",
    "hm01_obtained": "60M",
    "surge_defeated": "404M",
}


def evaluate_checkpoint(ckpt_path: Path, device: torch.device, num_episodes: int = 3, eval_seed: int = 100):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    global_step = int(ckpt["global_step"])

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

    env = MetricsWrapper(
        PokeGymWrapper(rom_path=cfg["rom_path"], max_episode_steps=cfg["max_episode_steps"])
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    returns, coords, badges_list = [], [], []
    all_milestones = {}
    total_steps = 0
    start_time = time.time()

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=eval_seed + ep)
            lstm_state = policy.get_initial_lstm_state(1, device)
            done = False
            last_metrics = {}

            while not done:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    action, _, _, _, lstm_state = policy.get_action_and_value(obs_t, lstm_state)

                obs, _, terminated, truncated, info = env.step(int(action.item()))
                done = terminated or truncated
                total_steps += 1
                if "metrics" in info:
                    last_metrics = info["metrics"]

            returns.append(float(last_metrics.get("episode_reward", 0.0)))
            coords.append(float(last_metrics.get("visited_coords", 0)))
            badges_list.append(int(last_metrics.get("badges", 0)))
            for k, v in last_metrics.get("milestones", {}).items():
                all_milestones[k] = min(all_milestones.get(k, v), v)

    env.close()
    elapsed = max(time.time() - start_time, 1e-6)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0

    return {
        "checkpoint": ckpt_path.name,
        "global_step": global_step,
        "mean_return": round(float(np.mean(returns)), 3),
        "mean_visited_coords": round(float(np.mean(coords)), 1),
        "max_badges": max(badges_list) if badges_list else 0,
        "milestones": ";".join(sorted(all_milestones.keys())) if all_milestones else "none",
        "eval_steps_per_sec": round(total_steps / elapsed, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_paths = sorted(
        Path("checkpoints").glob("ajepa_step_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )

    if not ckpt_paths:
        print("No checkpoints found in checkpoints/ajepa_step_*.pt")
        raise SystemExit(0)

    out_path = Path("logs/eval_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ckpt_path in ckpt_paths:
        row = evaluate_checkpoint(ckpt_path, device=device, num_episodes=3)
        rows.append(row)
        print(row)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nPufferAI Reference Benchmarks (Target Step Counts):", PUFFERAI_BENCHMARKS)
    print(f"Saved evaluation summary to {out_path}")