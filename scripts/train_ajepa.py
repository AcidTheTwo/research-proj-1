import argparse
import time
import random
from pathlib import Path
import yaml
import numpy as np
import gymnasium
from environment.wrappers.metrics_wrapper import MetricsWrapper
from environment.pokegym_wrapper import PokeGymWrapper
from utils.logger import ExperimentLogger


def make_env(rom_path, max_episode_steps, seed):
    def _thunk():
        env = MetricsWrapper(PokeGymWrapper(rom_path=rom_path, max_episode_steps=max_episode_steps))
        env.reset(seed=seed)
        return env
    return _thunk


if __name__ == "__main__":
    import torch
    from models.ajepa_model.policy import AJEPAPolicy

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    with open("config/ajepa.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    envs = gymnasium.vector.AsyncVectorEnv(
        [make_env(cfg["rom_path"], cfg["max_episode_steps"], cfg["seed"] + i) for i in range(cfg["num_envs"])],
        daemon=False,
    )
    policy = AJEPAPolicy(
        in_channels=cfg["in_channels"],
        latent_dim=cfg["latent_dim"],
        num_actions=cfg["num_actions"],
        action_embed_dim=cfg["action_embed_dim"],
        predictor_hidden_dim=cfg["predictor_hidden_dim"],
        lstm_hidden_size=cfg["lstm_hidden_size"],
        ema_decay=cfg["ema_decay"],
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["learning_rate"], eps=1e-5)

    S = cfg["num_steps"]
    N = cfg["num_envs"]
    global_step = 0
    start_update = 1

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["global_step"])
        start_update = (global_step // (S * N)) + 1
        print(f"Resumed from {args.resume} at step {global_step:,} (update {start_update})")

    logger = ExperimentLogger(
        log_dir=cfg["log_dir"],
        config=cfg,
        use_wandb=cfg["use_wandb"],
        wandb_project=cfg["wandb_project"],
    )

    obs_buf = torch.zeros((S + 1, N, 72, 80, 4), dtype=torch.uint8)
    actions_buf = torch.zeros((S, N), dtype=torch.long)
    logprobs_buf = torch.zeros((S, N), dtype=torch.float32)
    rewards_buf = torch.zeros((S, N), dtype=torch.float32)
    ext_rewards_buf = torch.zeros((S, N), dtype=torch.float32)
    dones_buf = torch.zeros((S + 1, N), dtype=torch.float32)
    values_buf = torch.zeros((S, N), dtype=torch.float32)

    next_obs, _ = envs.reset(seed=cfg["seed"])
    obs_buf[0] = torch.from_numpy(next_obs)
    dones_buf[0] = 0.0
    lstm_state = policy.get_initial_lstm_state(N, device)

    num_updates = cfg["total_timesteps"] // (S * N)
    envs_per_mb = max(1, N // cfg["num_minibatches"])
    intr_coef = float(cfg.get("intrinsic_reward_coef", 0.0))
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        for update in range(start_update, num_updates + 1):
            initial_lstm_state = (lstm_state[0].clone(), lstm_state[1].clone())
            update_start = time.time()

            with torch.no_grad():
                ep_returns = []
                latest_coords = []
                intr_rewards_sum = 0.0
                for t in range(S):
                    global_step += N
                    obs_t = obs_buf[t].to(device)
                    done_t = dones_buf[t].to(device)
                    action, logprob, _, value, lstm_state = policy.get_action_and_value(
                        obs_t, lstm_state, done=done_t
                    )
                    actions_buf[t] = action.cpu()
                    logprobs_buf[t] = logprob.cpu()
                    values_buf[t] = value.cpu()

                    next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
                    done_next = np.logical_or(terminated, truncated)
                    obs_buf[t + 1] = torch.from_numpy(next_obs)
                    ext_rew = torch.from_numpy(reward).float()
                    ext_rewards_buf[t] = ext_rew
                    dones_buf[t + 1] = torch.from_numpy(done_next).float()

                    if intr_coef > 0.0:
                        _, z_hat_next, z_target_next = policy.compute_jepa_latents(
                            obs_t, action, obs_buf[t + 1].to(device)
                        )
                        intr_err = ((z_hat_next - z_target_next) ** 2).mean(dim=-1).cpu()
                        intr_rew = torch.clamp(intr_err, 0.0, 2.0) * (1.0 - dones_buf[t + 1]) * intr_coef
                        rewards_buf[t] = ext_rew + intr_rew
                        intr_rewards_sum += float(intr_rew.mean().item())
                    else:
                        rewards_buf[t] = ext_rew

                    if "metrics" in infos:
                        latest_coords = infos["metrics"]["visited_coords"]
                        for i, is_done in enumerate(done_next):
                            if is_done:
                                ep_returns.append(float(infos["metrics"]["episode_reward"][i]))
                        if "milestones" in infos["metrics"]:
                            m_batch = infos["metrics"]["milestones"]
                            for name in m_batch:
                                if name.startswith("_"):
                                    continue
                                mask = m_batch.get(f"_{name}")
                                if mask is not None and np.any(mask):
                                    logger.check_and_log_milestones(
                                        global_step=global_step, env_milestones={name: True}
                                    )

                _, _, _, next_value, _ = policy.get_action_and_value(
                    obs_buf[S].to(device), lstm_state, done=dones_buf[S].to(device)
                )
                next_value = next_value.cpu()

                advantages_buf = torch.zeros_like(rewards_buf)
                lastgaelam = 0
                for t in reversed(range(S)):
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    nextvalues = next_value if t == S - 1 else values_buf[t + 1]
                    delta = rewards_buf[t] + cfg["gamma"] * nextvalues * nextnonterminal - values_buf[t]
                    advantages_buf[t] = lastgaelam = (
                        delta + cfg["gamma"] * cfg["gae_lambda"] * nextnonterminal * lastgaelam
                    )

                returns_buf = advantages_buf + values_buf

            for epoch in range(cfg["update_epochs"]):
                env_inds = np.random.permutation(N)
                for start in range(0, N, envs_per_mb):
                    mb_inds = env_inds[start : start + envs_per_mb]

                    mb_obs = obs_buf[:S, mb_inds].to(device)
                    mb_next_obs = obs_buf[1 : S + 1, mb_inds].to(device)
                    mb_actions = actions_buf[:, mb_inds].to(device)
                    mb_logprobs = logprobs_buf[:, mb_inds].to(device)
                    mb_adv = advantages_buf[:, mb_inds].to(device)
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    mb_returns = returns_buf[:, mb_inds].to(device)
                    mb_values = values_buf[:, mb_inds].to(device)
                    mb_dones = dones_buf[:S, mb_inds].to(device)
                    mb_next_dones = dones_buf[1 : S + 1, mb_inds].to(device)
                    mb_lstm = (initial_lstm_state[0][:, mb_inds], initial_lstm_state[1][:, mb_inds])

                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _, new_logprob, entropy, new_value, _ = policy.get_action_and_value(
                            mb_obs, mb_lstm, action=mb_actions, done=mb_dones
                        )
                        ratio = (new_logprob - mb_logprobs).exp()
                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg["clip_coef"], 1.0 + cfg["clip_coef"])
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        v_loss_unclipped = (new_value - mb_returns) ** 2
                        v_clipped = mb_values + torch.clamp(
                            new_value - mb_values, -cfg["vf_clip_coef"], cfg["vf_clip_coef"]
                        )
                        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - mb_returns) ** 2).mean()
                        entropy_loss = entropy.mean()
                        ppo_loss = pg_loss - cfg["ent_coef"] * entropy_loss + cfg["vf_coef"] * v_loss

                        flat_obs = mb_obs.reshape(-1, *mb_obs.shape[-3:])
                        flat_next_obs = mb_next_obs.reshape(-1, *mb_next_obs.shape[-3:])
                        flat_actions = mb_actions.reshape(-1)
                        valid = (1.0 - mb_next_dones).reshape(-1)

                        z_t, z_hat_next, z_target_next = policy.compute_jepa_latents(
                            flat_obs, flat_actions, flat_next_obs
                        )
                        pred_err = ((z_hat_next - z_target_next) ** 2).mean(dim=-1)
                        pred_loss = (pred_err * valid).sum() / (valid.sum() + 1e-8)

                        z_f = z_t.float()
                        std_z = torch.sqrt(z_f.var(dim=0) + 1e-4)
                        var_loss = torch.relu(1.0 - std_z).mean()
                        z_std_min = std_z.min().item()

                        z_c = z_f - z_f.mean(dim=0)
                        cov = (z_c.T @ z_c) / (z_c.shape[0] - 1)
                        cov.fill_diagonal_(0.0)
                        cov_loss = (cov ** 2).sum() / z_c.shape[1]

                        loss = (
                            ppo_loss
                            + cfg["jepa_loss_coef"] * pred_loss
                            + cfg["vicreg_var_coef"] * var_loss
                            + cfg["vicreg_cov_coef"] * cov_loss
                        )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["max_grad_norm"])
                    optimizer.step()
                    policy.update_target_encoder()

            obs_buf[0] = obs_buf[S]
            dones_buf[0] = dones_buf[S]

            elapsed = time.time() - update_start
            steps_per_sec = (S * N) / max(elapsed, 1e-6)
            peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            mean_ret = float(np.mean(ep_returns)) if ep_returns else float(ext_rewards_buf.sum(0).mean().item())
            mean_coords = float(np.mean(latest_coords)) if len(latest_coords) > 0 else 0.0

            metrics = {
                "steps_per_sec": round(steps_per_sec, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "episodic_return": round(mean_ret, 3),
                "intrinsic_reward": round(intr_rewards_sum, 4),
                "visited_coords": round(mean_coords, 1),
                "policy_entropy": round(entropy_loss.item(), 4),
                "ppo_loss": round(ppo_loss.item(), 4),
                "pred_loss": round(pred_loss.item(), 4),
                "var_loss": round(var_loss.item(), 4),
                "cov_loss": round(cov_loss.item(), 4),
                "z_std_min": round(z_std_min, 4),
            }
            logger.log_step(global_step, metrics)
            print(f"Update {update}/{num_updates} | Step {global_step:,} | {metrics}")

            if update % 500 == 0 or update == num_updates:
                torch.save(
                    {
                        "policy_state_dict": policy.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "config": cfg,
                    },
                    ckpt_dir / f"ajepa_step_{global_step}.pt",
                )
    except KeyboardInterrupt:
        print("\nTraining interrupted cleanly—closing envs and logger...")
    finally:
        envs.close()
        logger.close()