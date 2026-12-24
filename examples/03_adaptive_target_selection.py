#!/usr/bin/env python3
"""Run adaptive target-selection diagnostics and split-stream confirmation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from active_inference_power import (  # noqa: E402
    SelectionPolicySpec,
    evaluate_adaptive_target_selection,
    make_reference_action_scenario,
    make_static_null_binary_e_process_scenario,
    run_split_stream_confirmation,
    wilson_interval,
)
from examples._common import atomic_json, checkpoint, output_path, resume_value  # noqa: E402


def _paired_null_confirmation(n_pairs: int, *, seed: int, workers: int) -> dict[str, Any]:
    scenario = make_static_null_binary_e_process_scenario(horizon=12)
    steps = scenario.setting.max_steps
    policy = SelectionPolicySpec(max_steps=steps, confirmation_steps=steps)
    confidence = scenario.setting.confidence

    def run_pair(stream: np.random.SeedSequence) -> dict[str, Any]:
        selection_seed, first_seed, second_seed = map(int, stream.generate_state(3, dtype=np.uint64))
        first, second = (
            run_split_stream_confirmation(
                scenario, policy, selection_seed=selection_seed, confirmation_seed=confirmation_seed
            )
            for confirmation_seed in (first_seed, second_seed)
        )
        if first.selection != second.selection:
            raise ValueError("paired confirmation did not preserve the selection history")
        return {
            "selection_seed": selection_seed,
            "selected_target": first.selection.selected_target,
            "selection_stream_hash": first.selection_stream_hash,
            "confirmations": [
                {
                    "confirmation_seed": result.confirmation_seed,
                    "confirmation_stream_hash": result.confirmation_stream_hash,
                    "p_value": result.confirmation_p_value,
                    "rejected": result.rejected,
                }
                for result in (first, second)
            ],
        }

    streams = np.random.SeedSequence(seed).spawn(n_pairs)
    if workers == 1:
        pairs = [run_pair(stream) for stream in streams]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pairs = list(executor.map(run_pair, streams))

    arms = []
    # Each arm uses one outcome per independent pair, not two outcomes from
    # the same history as if they were separate selection replications.
    for arm in range(2):
        rejections = sum(pair["confirmations"][arm]["rejected"] for pair in pairs)
        arms.append({
            "n_reps": n_pairs,
            "null_rejection_count": rejections,
            "null_rejection_rate": rejections / n_pairs,
            "monte_carlo_interval": wilson_interval(rejections, n_pairs, confidence),
        })
    return {
        "scenario_id": scenario.scenario_id,
        "scenario_hash": scenario.configuration_hash,
        "null_hypothesis": "all targets are null in the static binary process",
        "policy": policy.to_mapping(),
        "alpha": scenario.setting.alpha,
        "confidence": confidence,
        "interval_method": "wilson_score",
        "n_pairs": n_pairs,
        "confirmation_arms": arms,
        "pairs": pairs,
        "claim_boundary": "Finite Monte Carlo diagnostic for the declared null, not a general calibration guarantee.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("fast", "release"), default="fast")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--write-completed-checkpoint",
        action="store_true",
        help="Save a replayable snapshot only after the full example run completes.",
    )
    parser.add_argument(
        "--replay-completed-checkpoint",
        action="store_true",
        help="Write results from a previously completed example snapshot; this does not resume partial work.",
    )
    args = parser.parse_args()
    n_reps = 8 if args.profile == "fast" else 1000
    scenario = make_reference_action_scenario(horizon=12)
    destination = output_path("03_adaptive_target_selection", args.output_root)
    checkpoint_path = destination / "checkpoint.json"
    if args.replay_completed_checkpoint:
        resumed = resume_value(checkpoint_path, n_reps)
        if resumed is None:
            raise FileNotFoundError(
                "--replay-completed-checkpoint requested but no completed snapshot exists: "
                f"{checkpoint_path}"
            )
        atomic_json(destination / "results.json", resumed)
        print(destination / "results.json")
        return 0
    payload = {
        "suite": "adaptive_target_selection",
        "scenario_id": scenario.scenario_id,
        "scenario_hash": scenario.configuration_hash,
        "methods": {
            method: evaluate_adaptive_target_selection(
                scenario, "adaptive_target", n_reps, seed=args.seed + index, method=method,
                workers=args.workers,
            )
            for index, method in enumerate(("lord_plus_plus", "saffron"))
        },
        "split_stream_confirmation": _paired_null_confirmation(
            n_reps, seed=args.seed + 10, workers=args.workers
        ),
        "claim_boundary": "Online-FDR summaries are conditional diagnostics requiring predictable target selection and conditional super-uniform evidence; environment shifts are not universal guarantees.",
    }
    if args.write_completed_checkpoint:
        checkpoint(checkpoint_path, payload, n_reps, n_reps)
    atomic_json(destination / "results.json", payload)
    print(destination / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
