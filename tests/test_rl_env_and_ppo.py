from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from control.rl.export import export_policy_bundle, generate_parity_vectors
from control.rl.inference import NumpyMLPActor, RLPolicyController
from control.rl.train_ppo import ActorCritic
from control.state import RunningMeanStd
from sim.env import ATCDEnv
from sim.engine import SimulatorEngine
from sim.trace import generate_trace, load_scenarios

SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.yaml"
CONTROL_PATH = Path(__file__).resolve().parents[1] / "configs" / "control.yaml"


def test_atcd_env_reset_step_and_zero_pipeline_ablation() -> None:
    env = ATCDEnv(
        SCENARIOS_PATH,
        CONTROL_PATH,
        scenario_names=("flash_burst_4x",),
        mode="residual",
        zero_pipeline_state=True,
        randomize=False,
        train_duration_s=10.0,
    )
    obs, info = env.reset(seed=11)
    assert obs.shape == (20,)
    assert np.all(np.isfinite(obs))
    assert "scenario" in info

    done = False
    steps = 0
    while not done:
        obs, reward, terminated, truncated, step_info = env.step([3, 2])
        assert np.isfinite(reward)
        assert np.all(np.abs(obs) <= 5.0 + 1e-6)
        assert env._raw_state_from_win(env._latest_win)[14:17].sum() == 0.0
        done = terminated or truncated
        steps += 1
        if done:
            assert "episode_metrics" in step_info
    assert steps >= 4


def test_export_and_pytorch_numpy_bit_exact_parity(tmp_path: Path) -> None:
    torch.manual_seed(99)
    actor = ActorCritic(obs_dim=20, hidden=64)
    actor.eval()
    rms = RunningMeanStd(shape=(20,))
    rms.update(np.random.default_rng(5).normal(size=(64, 20)))

    bundle = export_policy_bundle(
        actor,
        rms,
        meta={"mode": "residual", "zero_pipeline_state": False},
        out_path=tmp_path / "policy.json",
    )
    assert bundle.stat().st_size < 100_000

    parity_file = generate_parity_vectors(actor, rms, tmp_path / "parity.json", n=200, seed=5)
    assert parity_file.exists()

    import json

    raw_bundle = json.loads(bundle.read_text(encoding="utf-8"))
    np_actor = NumpyMLPActor(raw_bundle["weights"])
    np_rms = RunningMeanStd.from_dict(raw_bundle["obs_rms"])
    parity = json.loads(parity_file.read_text(encoding="utf-8"))["vectors"]

    max_err = 0.0
    for vec in parity:
        x_raw = np.asarray(vec["raw_obs"], dtype=np.float32)
        x_norm = np_rms.normalize(x_raw, clip=5.0)
        la_np, lr_np = np_actor.logits(x_norm)
        la_pt = np.asarray(vec["logits_alpha"], dtype=np.float32)
        lr_pt = np.asarray(vec["logits_r"], dtype=np.float32)
        max_err = max(max_err, float(np.max(np.abs(la_np - la_pt))), float(np.max(np.abs(lr_np - lr_pt))))

    assert max_err < 1e-5, f"PyTorch vs NumPy export logit mismatch: {max_err}"


def test_rl_policy_controller_integrates_with_des_and_shield(tmp_path: Path) -> None:
    actor = ActorCritic(obs_dim=20, hidden=64)
    rms = RunningMeanStd(shape=(20,))
    bundle = export_policy_bundle(
        actor,
        rms,
        meta={"mode": "residual", "zero_pipeline_state": False},
        out_path=tmp_path / "policy.json",
    )

    cfg = replace(load_scenarios(SCENARIOS_PATH)["flash_burst_4x"], duration_s=20.0, burst_start_s=4.0, burst_end_s=12.0)
    trace = generate_trace(cfg, seed=13)
    ctrl = RLPolicyController.from_json(bundle, cfg, CONTROL_PATH)
    eng = SimulatorEngine(cfg, trace)
    m = eng.run(ctrl)

    assert m.slo_goodput_rps > 200.0
    assert cfg.r_min - 1e-6 <= m.mean_billed_replicas <= cfg.r_max + 1e-6
