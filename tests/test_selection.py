"""Real split-stream selection and confirmation tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import FrameType
from typing import Any

import pytest
from scipy.stats import binomtest

from active_inference_power import (
    ActionLoopTrace,
    FiltrationEvent,
    SelectionPolicySpec,
    make_reference_action_scenario,
    make_static_binary_e_process_scenario,
    make_static_binary_split_confirmation_scenario,
    make_static_null_binary_e_process_scenario,
    run_action_loop,
    run_split_stream_confirmation,
    simulate_split_stream_confirmation,
)
from active_inference_power.schema import validate_suite_result
from active_inference_power.selection import _choose_target


def test_split_stream_has_distinct_hashes_and_visible_filtration() -> None:
    scenario = make_static_binary_split_confirmation_scenario(horizon=4)
    result = run_split_stream_confirmation(
        scenario,
        SelectionPolicySpec(strategy="minimum_p", max_steps=4, confirmation_steps=4),
        selection_seed=12,
        confirmation_seed=13,
    )
    assert result.validity == "formal_conditional_split_confirmation"
    assert result.selection_stream_hash != result.confirmation_stream_hash
    assert result.selection.visible_only
    assert all(not event.hidden_state_exposed for event in result.selection.events)
    assert result.selection.selected_target in (0, 1)
    assert 0.0 <= result.confirmation_p_value <= 1.0
    assert result.validity_assumptions == scenario.setting.evidence_assumptions
    # Repeating the declared alpha is compatible but cannot create a distinct,
    # unrecorded decision threshold or confirmation-stream hash.
    declared_alpha = run_split_stream_confirmation(
        scenario,
        SelectionPolicySpec(strategy="minimum_p", max_steps=4, confirmation_steps=4),
        selection_seed=12,
        confirmation_seed=13,
        alpha=scenario.setting.alpha,
    )
    assert declared_alpha.confirmation_stream_hash == result.confirmation_stream_hash
    assert declared_alpha.rejected is (result.confirmation_p_value <= scenario.setting.alpha)
    with pytest.raises(ValueError, match="exactly match"):
        run_split_stream_confirmation(
            scenario,
            selection_seed=12,
            confirmation_seed=13,
            alpha=0.01,
        )


def test_split_selection_is_invariant_to_confirmation_observations() -> None:
    scenario = make_static_null_binary_e_process_scenario(
        reliability=0.6, horizon=4, alpha=0.45
    )
    policy = SelectionPolicySpec(
        strategy="minimum_p", max_steps=4, confirmation_steps=1
    )
    selection_seed = 12
    selection_only = run_action_loop(
        scenario, "adaptive_target", seed=selection_seed, max_steps=policy.max_steps
    )
    expected_evidence, expected_target = min(
        (step.p_value, step.target) for step in selection_only.steps
    )

    selector_inputs: list[ActionLoopTrace] = []

    def capture_selector_input(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is _choose_target.__code__:
            selector_inputs.append(frame.f_locals["trace"])

    def assert_clean_selector_input(trace: ActionLoopTrace) -> None:
        assert tuple(step.observation for step in trace.steps) == tuple(
            step.observation for step in selection_only.steps
        ), "selector observation history differs"
        assert trace == selection_only

    # Observe the real selector calls without replacing the selector or the RNG.
    previous_profiler = sys.getprofile()
    sys.setprofile(capture_selector_input)
    try:
        first, second = (
            run_split_stream_confirmation(
                scenario, policy, selection_seed=selection_seed, confirmation_seed=seed
            )
            for seed in (0, 42)
        )
        # Inject a real confirmation observation at the actual input, leaving
        # both the evidence and the recorded pre-step prefixes unchanged.
        last = selection_only.steps[-1]
        leaked_observation = next(
            result.confirmation_observations[0]
            for result in (first, second)
            if result.confirmation_observations[0] != last.observation
        )
        contaminated = replace(
            selection_only,
            steps=(*selection_only.steps[:-1], replace(last, observation=leaked_observation)),
        )
        assert _choose_target(
            contaminated, policy.strategy, scenario.setting.family_size, policy.evidence_observable
        ) == (expected_target, expected_evidence)
    finally:
        sys.setprofile(previous_profiler)

    clean_first, clean_second, leaked = selector_inputs
    assert_clean_selector_input(clean_first)
    assert_clean_selector_input(clean_second)
    with pytest.raises(AssertionError, match="selector observation history differs"):
        assert_clean_selector_input(leaked)

    # The paired seeds change actual outcomes and decisions, not just the hash.
    assert first.confirmation_observations != second.confirmation_observations
    assert first.rejected != second.rejected
    assert not first.selected_target_truth and not second.selected_target_truth

    def assert_selection_events(events: tuple[FiltrationEvent, ...]) -> None:
        assert len(events) == len(selection_only.steps)
        for time, event in enumerate(events):
            prefix = selection_only.steps[:time]
            assert event.time == time
            assert event.visible_observations == tuple(
                step.observation for step in prefix if step.observation is not None
            ), f"selection observation prefix differs at time {time}"
            assert event.visible_actions == tuple(step.action for step in prefix)
            assert event.visible_evidence == tuple(step.p_value for step in prefix)

    for result in (first, second):
        assert_selection_events(result.selection.events)
        assert result.selection.selected_target == expected_target
        assert result.selection.selected_target_evidence == expected_evidence
    assert first.selection_stream_hash == second.selection_stream_hash


def test_adaptive_example_reports_paired_null_confirmation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    example = "03_adaptive_target_selection"
    subprocess.run(
        [sys.executable, str(root / "examples" / f"{example}.py"),
         "--profile", "fast", "--output-root", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True,
    )
    payload = json.loads((tmp_path / example / "results.json").read_text(encoding="utf-8"))
    summary = payload["split_stream_confirmation"]
    scenario = make_static_null_binary_e_process_scenario(horizon=12)
    policy = SelectionPolicySpec(max_steps=12, confirmation_steps=12)
    assert summary["scenario_hash"] == scenario.configuration_hash
    assert summary["policy"] == policy.to_mapping()
    assert summary["alpha"] == scenario.setting.alpha
    assert summary["confidence"] == scenario.setting.confidence
    assert summary["interval_method"] == "wilson_score"
    pairs = summary["pairs"]
    n_pairs = summary["n_pairs"]
    assert n_pairs == len(pairs) == 8
    assert all(len(pair["confirmations"]) == 2 for pair in pairs)
    assert all(len({
        pair["selection_seed"], *(arm["confirmation_seed"] for arm in pair["confirmations"])
    }) == 3 for pair in pairs)

    pair = pairs[0]
    for arm in pair["confirmations"]:
        observed = run_split_stream_confirmation(
            scenario, policy, selection_seed=pair["selection_seed"],
            confirmation_seed=arm["confirmation_seed"],
        )
        assert not observed.selected_target_truth
        assert pair["selected_target"] == observed.selection.selected_target
        assert pair["selection_stream_hash"] == observed.selection_stream_hash
        assert arm["confirmation_stream_hash"] == observed.confirmation_stream_hash
        assert arm["p_value"] == observed.confirmation_p_value

    assert len(summary["confirmation_arms"]) == 2
    for index, arm in enumerate(summary["confirmation_arms"]):
        p_values = [pair["confirmations"][index]["p_value"] for pair in pairs]
        decisions = [p_value <= scenario.setting.alpha for p_value in p_values]
        assert [pair["confirmations"][index]["rejected"] for pair in pairs] == decisions
        count = sum(decisions)
        interval = binomtest(count, n_pairs).proportion_ci(
            confidence_level=scenario.setting.confidence, method="wilson"
        )
        assert arm == {
            "n_reps": n_pairs,
            "null_rejection_count": count,
            "null_rejection_rate": count / n_pairs,
            "monte_carlo_interval": pytest.approx([interval.low, interval.high]),
        }


def test_split_stream_simulation_and_suite_schema() -> None:
    scenario = make_static_binary_split_confirmation_scenario(horizon=3)
    summary = simulate_split_stream_confirmation(scenario, 6, seed=22)
    assert summary["n_reps"] == 6
    assert summary["selection_streams"] == summary["confirmation_streams"] == 6
    assert summary["validity"] == "formal_conditional_split_confirmation"
    assert summary["power_estimand"] == (
        "conditional_confirmation_rejection_given_selected_target_true"
    )
    assert summary["fwer_estimand"] == "single_confirmed_target_false_rejection_rate"
    assert summary["assumptions"] == list(scenario.setting.evidence_assumptions)
    assert summary["rejection_count"] == (
        summary["true_target_joint_rejection_count"]
        + summary["false_rejection_count"]
    )
    assert summary["true_target_joint_rejection_count"] <= summary[
        "true_target_selection_count"
    ]
    assert summary["power_defined"] is (
        summary["true_target_selection_count"] > 0
    )
    if summary["power_defined"]:
        assert summary["power"] == pytest.approx(
            summary["true_target_joint_rejection_count"]
            / summary["true_target_selection_count"]
        )
    else:
        assert summary["power"] is None
    suite: dict[str, Any] = {
        "suite_name": "split",
        "scenarios": [scenario.scenario_id],
        "policies": ["adaptive_target"],
        "operating_characteristics": [],
        "online_fdr": {},
        "claim_boundary": "conditional",
        "split_stream_confirmation": summary,
    }
    with pytest.raises(ValueError):
        validate_suite_result(suite)
    suite["operating_characteristics"] = [{
        "scenario_id": scenario.scenario_id,
        "scenario_hash": scenario.configuration_hash,
        "policy": "adaptive_target",
        "n_reps": 1,
        "summary": {"power": 0.0, "fdr": 0.0, "fwer": 0.0},
        "validity": "diagnostic",
    }]
    validate_suite_result(suite)
    wrong_power = 0.0 if summary["power"] != 0.0 else 1.0
    with pytest.raises(ValueError, match="selected-true denominator"):
        validate_suite_result(
            {
                **suite,
                "split_stream_confirmation": {**summary, "power": wrong_power},
            }
        )


def test_split_stream_marks_conditional_power_not_estimable_without_true_selection() -> None:
    scenario = make_static_binary_e_process_scenario(horizon=3)
    summary = simulate_split_stream_confirmation(
        scenario,
        3,
        seed=22,
        policy=SelectionPolicySpec(
            strategy="least_informed", max_steps=3, confirmation_steps=3
        ),
    )
    assert summary["true_target_selection_count"] == 0
    assert summary["true_target_joint_rejection_count"] == 0
    assert summary["power_defined"] is False
    assert summary["power"] is None
    assert summary["true_target_selection_rate"] == 0.0
    assert summary["true_target_joint_rejection_rate"] == 0.0


def test_richer_context_is_explicitly_diagnostic() -> None:
    result = run_split_stream_confirmation(
        make_reference_action_scenario(horizon=3), selection_seed=30, confirmation_seed=31
    )
    assert result.validity == "conditional_split_confirmation_diagnostic"
    with pytest.raises(ValueError):
        run_split_stream_confirmation(
            make_static_binary_e_process_scenario(horizon=2),
            selection_seed=4,
            confirmation_seed=4,
        )


def test_selection_contract_rejects_invalid_policy_and_missing_confirmation() -> None:
    with pytest.raises(ValueError):
        SelectionPolicySpec(strategy="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SelectionPolicySpec(max_steps=0)
    scenario = make_static_binary_e_process_scenario(horizon=2)
    altered = replace(scenario.process, missing_probability=0.999999)
    with pytest.raises(ValueError):
        run_split_stream_confirmation(replace(scenario, process=altered), selection_seed=5, confirmation_seed=6)
