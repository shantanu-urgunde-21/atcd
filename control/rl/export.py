from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from control.state import RunningMeanStd


def _to_f32_list(tensor: torch.Tensor) -> list[Any]:
    arr = tensor.detach().cpu().numpy().astype(np.float64)
    return np.round(arr, 6).tolist()


def export_policy_bundle(
    actor_module: Any,
    obs_rms: RunningMeanStd,
    meta: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Export trained 2x64 Tanh MLP weights and frozen RunningMeanStd to compact JSON."""
    payload = {
        "meta": meta,
        "obs_rms": obs_rms.to_dict(),
        "weights": {
            "fc1_weight": _to_f32_list(actor_module.actor_fc1.weight),
            "fc1_bias": _to_f32_list(actor_module.actor_fc1.bias),
            "fc2_weight": _to_f32_list(actor_module.actor_fc2.weight),
            "fc2_bias": _to_f32_list(actor_module.actor_fc2.bias),
            "head_alpha_weight": _to_f32_list(actor_module.head_alpha.weight),
            "head_alpha_bias": _to_f32_list(actor_module.head_alpha.bias),
            "head_r_weight": _to_f32_list(actor_module.head_r.weight),
            "head_r_bias": _to_f32_list(actor_module.head_r.bias),
        },
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return dest


def generate_parity_vectors(
    actor_module: Any,
    obs_rms: RunningMeanStd,
    out_path: str | Path,
    *,
    n: int = 1000,
    seed: int = 0,
) -> Path:
    """Generate raw state + PyTorch output logit pairs for Go vs Python parity testing."""
    rng = np.random.default_rng(seed)
    # Mix standard observations with extreme edge values to test clipping & Tanh saturation.
    raw_normal = rng.normal(loc=obs_rms.mean, scale=np.sqrt(obs_rms.var + 1e-4), size=(n - 100, 20))
    raw_extreme = rng.uniform(-10.0, 20.0, size=(100, 20))
    raw_all = np.vstack([raw_normal, raw_extreme]).astype(np.float32)

    vectors: list[dict[str, Any]] = []
    actor_module.eval()
    with torch.no_grad():
        for i in range(n):
            raw_x = raw_all[i]
            norm_x = obs_rms.normalize(raw_x, clip=5.0)
            t_in = torch.from_numpy(norm_x).unsqueeze(0)
            la, lr, _ = actor_module(t_in)
            vectors.append(
                {
                    "raw_obs": [float(v) for v in raw_x],
                    "norm_obs": [float(v) for v in norm_x],
                    "logits_alpha": [float(v) for v in la.squeeze(0).cpu().numpy()],
                    "logits_r": [float(v) for v in lr.squeeze(0).cpu().numpy()],
                }
            )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"vectors": vectors}, separators=(",", ":")), encoding="utf-8")
    return dest
