#!/usr/bin/env python
"""Analyze paired intermediate states for forced-expert inference paths.

The script reads the per-step .pt files written by
`save_states_dir=...` and the FID JSONs from the forced-expert screen.
It deliberately does NOT fabricate a reference trajectory: true state and
prediction errors against an external reference are reported as unavailable.
The reported "prediction_gap" values are only distances between the model's
own x0-prediction outputs, not ground-truth errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


SEQUENCES = ("AAA", "BAA", "BAB", "ABA", "AAB", "BBB")
FID_LABELS = (
    "nfe1-A",
    "nfe2-AA",
    "nfe2-BA",
    "nfe2-AB",
    "nfe2-BB",
    "nfe3-AAA",
    "nfe3-BAA",
    "nfe3-BAB",
    "nfe3-ABA",
    "nfe3-AAB",
    "nfe3-BBB",
)


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).flatten(1).sum(dim=1).mean().item())


def _l2_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).flatten(1).norm(dim=1).mean().item())


def _cos_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(_flat(a), _flat(b), dim=1).mean().item())


def load_sequence(base: Path, seq: str):
    states = []
    for step in range(3):
        path = base / "states" / seq / f"step_{step:03d}.pt"
        if not path.exists():
            return None
        states.append(torch.load(path, map_location="cpu", weights_only=False))
    return states


def fid_value(base: Path, label: str):
    path = base / f"{label}-fidfdd.json"
    if not path.exists():
        return None
    obj = json.loads(path.read_text())
    out = {}
    for key, item in obj.items():
        out[key] = list(item["results"].values())[0]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="experiments/bico/v3-expert-diagnostics")
    args = parser.parse_args()
    base = Path(args.base)
    states = {seq: load_sequence(base, seq) for seq in SEQUENCES}
    missing = [seq for seq, value in states.items() if value is None]
    if missing:
        print("MISSING STATE SEQUENCES:", missing)

    result = {
        "base": str(base),
        "sequences": list(SEQUENCES),
        "initial_noise_seeds": "0-31",
        "time_grid": [1.0, 0.9, 0.5, 0.0],
        "tau_route": 0.20,
        "n_states": None,
        "reference_state_error": {
            "available": False,
            "reason": "No reliable external reference trajectory is available; "
                      "model predictions are not treated as ground truth.",
        },
        "prediction_error": {
            "available": False,
            "reason": "Absolute prediction error requires a reliable reference; "
                      "only model-output prediction gaps are reported.",
        },
    }

    def pair_metrics(a_states, b_states, a_name, b_name):
        if a_states is None or b_states is None:
            return {"available": False}
        out = {"available": True, "a": a_name, "b": b_name}
        for step in range(3):
            sa, sb = a_states[step], b_states[step]
            out[f"step{step}"] = {
                "state_mse": _mse_per_sample(sa["x_next"], sb["x_next"]),
                "state_l2": _l2_mean(sa["x_next"], sb["x_next"]),
                "prediction_gap_mse": _mse_per_sample(sa["x_denoised"], sb["x_denoised"]),
                "prediction_gap_l2": _l2_mean(sa["x_denoised"], sb["x_denoised"]),
                "update_cosine": _cos_mean(
                    sa["x_next"] - sa["x_cur"], sb["x_next"] - sb["x_cur"]
                ),
                "input_mse": _mse_per_sample(sa["x_cur"], sb["x_cur"]),
            }
        return out

    # B vs A on the first interval (1.0 -> 0.9), and A vs A on the
    # second interval (0.9 -> 0.5).  BAA and AAA share the same initial x0.
    result["first_step_B_vs_A"] = pair_metrics(states["BAA"], states["AAA"], "BAA", "AAA")
    # Third-step comparison after the identical B->A prefix.
    result["third_step_B_vs_A_after_BA"] = pair_metrics(states["BAB"], states["BAA"], "BAB", "BAA")

    if states["BAA"] is not None and states["AAA"] is not None:
        result["n_states"] = int(states["BAA"][0]["x_cur"].shape[0])
        result["shared_x0_check"] = {
            "BAA_vs_AAA_mse": _mse_per_sample(
                states["BAA"][0]["x_cur"], states["AAA"][0]["x_cur"]
            ),
        }
    if states["BAB"] is not None and states["BAA"] is not None:
        result["shared_BA_prefix_check"] = {
            "step2_input_mse": _mse_per_sample(
                states["BAB"][2]["x_cur"], states["BAA"][2]["x_cur"]
            ),
        }

    result["fid"] = {
        label: value for label in FID_LABELS
        if (value := fid_value(base, label)) is not None
    }
    result["notes"] = [
        "All state comparisons use the same seeds 0-31 and the same "
        "time grid [1.0, 0.9, 0.5, 0.0].",
        "Forced expert identity overrides raw-delta routing; tau_route is "
        "kept at 0.20 but is not used to replace a forced expert.",
        "True state error E_B/E_A/E_BA/E_AA against x_ref is unavailable; "
        "no reference trajectory was fabricated.",
        "The model-output prediction_gap is a distance between the model's "
        "own x0 predictions, not a ground-truth prediction error.",
    ]

    out_path = base / "forced_expert_analysis.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
