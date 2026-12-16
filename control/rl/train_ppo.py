from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

_ROOT = Path(__file__).resolve().parents[2]
_GEN_PY = _ROOT / "gen" / "python"
if str(_GEN_PY) not in sys.path:
    sys.path.insert(0, str(_GEN_PY))

from control.rl.export import export_policy_bundle, generate_parity_vectors
from control.state import RunningMeanStd
from sim.env import ATCDEnv, DELTA_ALPHA, DELTA_R


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """20 -> 64 (Tanh) -> 64 (Tanh) -> MultiDiscrete([7, 6]) with separate critic tower."""

    def __init__(self, obs_dim: int = 20, hidden: int = 64) -> None:
        super().__init__()
        self.actor_fc1 = layer_init(nn.Linear(obs_dim, hidden))
        self.actor_fc2 = layer_init(nn.Linear(hidden, hidden))
        # Near-zero head initialization ensures Day-0 Residual-PPO mirrors Little's Law anchor.
        self.head_alpha = layer_init(nn.Linear(hidden, len(DELTA_ALPHA)), std=0.01)
        self.head_r = layer_init(nn.Linear(hidden, len(DELTA_R)), std=0.01)

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.actor_fc1(x))
        h = torch.tanh(self.actor_fc2(h))
        return self.head_alpha(h), self.head_r(h), self.critic(x).squeeze(-1)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        la, lr, val = self.forward(x)
        dist_a = Categorical(logits=la)
        dist_r = Categorical(logits=lr)
        if action is None:
            a0 = dist_a.sample()
            a1 = dist_r.sample()
            action = torch.stack([a0, a1], dim=-1)
        else:
            a0 = action[:, 0]
            a1 = action[:, 1]
        logprob = dist_a.log_prob(a0) + dist_r.log_prob(a1)
        entropy = dist_a.entropy() + dist_r.entropy()
        return action, logprob, entropy, val


def make_env_fn(
    scenarios_yaml: str,
    control_yaml: str,
    mode: str,
    zero_pipeline_state: bool,
    seed: int,
    train_duration_s: float,
) -> callable:
    def _thunk() -> ATCDEnv:
        env = ATCDEnv(
            scenarios_yaml=scenarios_yaml,
            control_yaml=control_yaml,
            mode=mode,
            zero_pipeline_state=zero_pipeline_state,
            randomize=True,
            train_duration_s=train_duration_s,
            enable_shield=True,
            update_obs_rms=False,
        )
        env.action_space.seed(seed)
        return env

    return _thunk


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, args.torch_threads))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    shared_rms = RunningMeanStd(shape=(20,))
    envs = gym.vector.AsyncVectorEnv(
        [
            make_env_fn(
                args.scenarios_yaml,
                args.control_yaml,
                args.mode,
                args.no_pipeline,
                args.seed + i,
                args.train_duration_s,
            )
            for i in range(args.num_envs)
        ]
    )

    num_steps = args.num_steps
    batch_size = args.num_envs * num_steps
    minibatch_size = max(16, batch_size // args.num_minibatches)
    num_updates = max(1, args.total_timesteps // batch_size)

    agent = ActorCritic(obs_dim=20, hidden=64)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    obs_buf = torch.zeros((num_steps, args.num_envs, 20), dtype=torch.float32)
    act_buf = torch.zeros((num_steps, args.num_envs, 2), dtype=torch.long)
    logp_buf = torch.zeros((num_steps, args.num_envs), dtype=torch.float32)
    rew_buf = torch.zeros((num_steps, args.num_envs), dtype=torch.float32)
    done_buf = torch.zeros((num_steps, args.num_envs), dtype=torch.float32)
    val_buf = torch.zeros((num_steps, args.num_envs), dtype=torch.float32)

    raw_obs, _ = envs.reset(seed=[args.seed + i for i in range(args.num_envs)])
    shared_rms.update(raw_obs)
    next_obs = torch.from_numpy(
        np.stack([shared_rms.normalize(raw_obs[i], clip=5.0) for i in range(args.num_envs)])
    )
    next_done = torch.zeros(args.num_envs, dtype=torch.float32)

    t_start = time.time()
    global_step = 0
    recent_returns: list[float] = []
    ep_ret = np.zeros(args.num_envs, dtype=np.float64)

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / float(num_updates)
        optimizer.param_groups[0]["lr"] = frac * args.lr

        for step in range(num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            act_buf[step] = action
            logp_buf[step] = logprob
            val_buf[step] = value

            raw_next, rewards, terminated, truncated, _ = envs.step(action.cpu().numpy())
            dones = np.logical_or(terminated, truncated)
            ep_ret += rewards
            for idx, d in enumerate(dones):
                if d:
                    recent_returns.append(float(ep_ret[idx]))
                    ep_ret[idx] = 0.0

            shared_rms.update(raw_next)
            norm_next = np.stack([shared_rms.normalize(raw_next[i], clip=5.0) for i in range(args.num_envs)])
            rew_buf[step] = torch.from_numpy(rewards.astype(np.float32))
            next_obs = torch.from_numpy(norm_next)
            next_done = torch.from_numpy(dones.astype(np.float32))

        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * nextvalues * nextnonterminal - val_buf[t]
                last_gae = delta + args.gamma * args.gae_lambda * nextnonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape((-1, 20))
        b_act = act_buf.reshape((-1, 2))
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        inds = np.arange(batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                _, newlogp, entropy, newval = agent.get_action_and_value(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()

                mb_adv = b_adv[mb]
                if len(mb_adv) > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = (newval - b_ret[mb]) ** 2
                v_clipped = b_val[mb] + torch.clamp(newval - b_val[mb], -args.clip_coef, args.clip_coef)
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        if update % max(1, num_updates // 5) == 0 or update == num_updates:
            mean_ret = float(np.mean(recent_returns[-20:])) if recent_returns else 0.0
            sps = int(global_step / max(time.time() - t_start, 1e-6))
            print(
                f"update={update}/{num_updates} step={global_step} mean_ep_ret={mean_ret:.3f} sps={sps}"
            )

    envs.close()

    meta = {
        "mode": args.mode,
        "zero_pipeline_state": bool(args.no_pipeline),
        "seed": int(args.seed),
        "total_timesteps": int(global_step),
    }
    out_pol = export_policy_bundle(agent, shared_rms, meta, args.out_policy)
    print(f"Exported policy bundle -> {out_pol} ({out_pol.stat().st_size} bytes)")
    if args.out_parity:
        out_par = generate_parity_vectors(agent, shared_rms, args.out_parity, n=1000, seed=args.seed)
        print(f"Exported parity vectors -> {out_par} ({out_par.stat().st_size} bytes)")


def main() -> None:
    p = argparse.ArgumentParser(description="CleanRL Residual-PPO trainer for ATCD.")
    p.add_argument("--scenarios-yaml", type=str, default=str(_ROOT / "configs" / "scenarios.yaml"))
    p.add_argument("--control-yaml", type=str, default=str(_ROOT / "configs" / "control.yaml"))
    p.add_argument("--mode", choices=("residual", "direct"), default="residual")
    p.add_argument("--no-pipeline", action="store_true", help="Zero warming-pipeline state dims [14:17]")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--total-timesteps", type=int, default=12000)
    p.add_argument("--train-duration-s", type=float, default=60.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--out-policy", type=str, default="artifacts/policy_residual_ppo.json")
    p.add_argument("--out-parity", type=str, default="")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
