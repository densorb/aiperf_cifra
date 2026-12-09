# SPDX-License-Identifier: Apache-2.0
"""Focused contracts for context overflow, arrival modes and false-pass prevention."""

from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from cifra48.evaluation import evaluate_records
from cifra48.planning import check_context, compile_config, load_experiment
from cifra48.schema import PilotExperiment


@pytest.fixture
async def experiment() -> PilotExperiment:
    """Load the checked-in mock contract without any endpoint or tokenizer access."""
    return await load_experiment(Path("cifra48/experiments/mock-smoke.toml"))


def record(request_id: str, *, failed: bool = False) -> dict:
    """Small export-shaped record with known millisecond timings."""
    return {
        "metadata": {
            "benchmark_phase": "profiling",
            "was_cancelled": False,
            "x_request_id": request_id,
        },
        "error": {"message": "injected failure"} if failed else None,
        "metrics": {}
        if failed
        else {
            "time_to_first_token": {"value": 20.0, "unit": "ms"},
            "request_latency": {"value": 100.0, "unit": "ms"},
        },
    }


def summary(success: int, failed: int) -> dict:
    """Aggregate counts consistent with upstream request-count semantics."""
    return {
        "is_complete": True,
        "request_count": {"avg": success},
        "error_request_count": {"avg": failed},
    }


async def test_context_reserves_output_and_guard(experiment: PilotExperiment) -> None:
    """An input that fits alone must still fail when its output will overflow."""
    with pytest.raises(ValueError, match="Context overflow"):
        check_context(experiment, [4090, 10])
    assert check_context(experiment, [10, 20])["effective_context_tokens"] == 4096


@pytest.mark.parametrize("mode", ["constant", "poisson"])
async def test_rate_modes_reach_upstream_validation(
    experiment: PilotExperiment, tmp_path: Path, mode: str
) -> None:
    """Rate and duration must survive translation, including the drain window."""
    data = experiment.model_dump()
    data["load"].update(mode=mode, rate=2.0, duration=4.0, grace=7.0)
    config = compile_config(type(experiment).model_validate(data), tmp_path)
    phase = config["benchmark"]["phases"][-1]
    assert (phase["type"], phase["rate"], phase["duration"], phase["grace_period"]) == (
        mode,
        2.0,
        4.0,
        7.0,
    )


async def test_unknown_configuration_fields_are_rejected(
    experiment: PilotExperiment,
) -> None:
    """A misspelled setting cannot be ignored and produce misleading numbers."""
    data = experiment.model_dump()
    data["load"]["request_rait"] = 20.0
    with pytest.raises(ValidationError):
        type(experiment).model_validate(data)


async def test_interpolation_in_payload_is_rejected(
    experiment: PilotExperiment,
) -> None:
    """AIPerf's config loader must not rewrite the recorded literal corpus."""
    data = experiment.model_dump()
    data["prompts"] = ["Summarize ${PRIVATE_ENV_VALUE}"]
    with pytest.raises(ValidationError, match="interpolation"):
        type(experiment).model_validate(data)


async def test_mock_tokenizer_is_rejected_for_real_model(
    experiment: PilotExperiment,
) -> None:
    """A nominal context budget needs the target tokenizer for real-model plans."""
    data = experiment.model_dump()
    data["route"] = {"kind": "direct", "url": "http://10.200.241.26:9000"}
    with pytest.raises(ValidationError, match="local tokenizer"):
        type(experiment).model_validate(data)


async def test_complete_failures_are_valid_failed_experiments(
    experiment: PilotExperiment,
) -> None:
    """All errors are valid evidence of failure, never a passing zero latency."""
    verdict = evaluate_records(
        experiment, summary(0, 8), [record(str(i), failed=True) for i in range(8)]
    )
    assert (verdict["run_status"], verdict["product_status"]) == ("valid", "fail")
    assert verdict["ttft_p95_ms"] is None


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "wrong-unit", "summary-count"]
)
async def test_incomplete_or_inconsistent_evidence_cannot_pass(
    experiment: PilotExperiment, problem: str
) -> None:
    """Corruption must fail closed even when all remaining requests look fast."""
    records = [record(str(i)) for i in range(8)]
    aggregate = summary(8, 0)
    if problem == "missing":
        records.pop()
    elif problem == "duplicate":
        records[-1] = deepcopy(records[0])
    elif problem == "wrong-unit":
        records[0]["metrics"]["request_latency"]["unit"] = "s"
    else:
        aggregate["request_count"]["avg"] = 80
    verdict = evaluate_records(experiment, aggregate, records)
    assert (verdict["run_status"], verdict["product_status"]) == (
        "invalid",
        "not-evaluated",
    )


async def test_warmup_errors_do_not_contaminate_profiling_slo(
    experiment: PilotExperiment,
) -> None:
    """Warmup belongs to its own phase, rather than the measured population."""
    warmup = record("warmup", failed=True)
    warmup["metadata"]["benchmark_phase"] = "warmup"
    verdict = evaluate_records(
        experiment, summary(8, 0), [warmup, *[record(str(i)) for i in range(8)]]
    )
    assert (verdict["run_status"], verdict["product_status"]) == ("valid", "pass")
