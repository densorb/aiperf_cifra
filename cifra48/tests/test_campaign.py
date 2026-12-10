# SPDX-License-Identifier: Apache-2.0
"""Campaign continuation, workload context and bounded evidence regression checks."""

import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

from cifra48.conversations import conversation_budget, conversation_records
from cifra48.planning import compile_config, load_experiment
from cifra48.schema import PilotExperiment


def load_script(name: str):
    """Import the same stdlib script delivered to CI or a remote host."""
    spec = importlib.util.spec_from_file_location(name, f"deploy/ci/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_campaign_serializes_cases_and_does_not_gate_on_success() -> None:
    planner = load_script("campaign-plan")
    config = tomllib.loads(Path("cifra48/experiments/day-campaign.toml").read_text())
    cases = planner.build_cases(config, "day")
    assert {100, 128, 500} <= {case["concurrency"] for case in cases}
    assert {"matrix", "repeat", "arrival", "burst-recovery", "soak"} == {
        case["group"] for case in cases
    }
    assert max(case["duration"] + case["grace"] + 180 for case in cases) <= 1200
    pipeline = json.loads(
        planner.render(
            {
                "campaign_id": "day-12",
                "deadline": "2026-12-11T00:00:00+00:00",
                "program": "day",
                "pipeline_id": 12,
                "cases": cases,
            }
        )
    )
    assert len(set(pipeline["stages"])) == len(cases) + 1
    for case in cases:
        job = pipeline[f"case-{case['index']:04d}"]
        assert job["when"] == "always" and job["allow_failure"] is True
        assert "needs" not in job
    assert "needs" not in pipeline["campaign:report"]
    assert len(planner.build_cases(config, "acceptance")) == 4


@pytest.mark.parametrize("mode", ["linear", "fork", "spawn"])
async def test_conversation_preflights_history_and_routes_native_dag(mode: str) -> None:
    base = await load_experiment(Path("cifra48/experiments/mock-smoke.toml"))
    data = base.model_dump()
    data["conversation"] = {"mode": mode, "turns": 4, "fanout": 2, "think_time_ms": 0}
    data["load"].update(concurrency=500, requests=1000)
    experiment = PilotExperiment.model_validate(data)
    records = conversation_records(experiment)
    budget = conversation_budget(experiment, records)
    config = compile_config(experiment, Path("/tmp/campaign-unit"))
    assert config["benchmark"]["dataset"]["format"] == "dag_jsonl"
    assert config["benchmark"]["phases"][-1]["sessions"] >= 500
    data["model"].update(
        model_context=budget["max_reserved_tokens"] - 1,
        engine_context=budget["max_reserved_tokens"] - 1,
        route_context=budget["max_reserved_tokens"] - 1,
    )
    with pytest.raises(ValueError, match="Context overflow"):
        conversation_budget(PilotExperiment.model_validate(data), records)


def test_secret_scan_streams_across_chunks_and_compressed_files(tmp_path: Path) -> None:
    import gzip

    host = load_script("benchmark-host")
    path = tmp_path / "large.jsonl"
    secret = b"private-boundary-value"
    path.write_bytes(b"a" * (1024 * 1024 - 4) + secret + b"tail")
    assert host.contains_secret(path, secret)
    compressed = tmp_path / "large.jsonl.gz"
    with gzip.open(compressed, "wb") as stream:
        stream.write(path.read_bytes())
    assert host.contains_secret(compressed, secret)
    assert not host.contains_secret(compressed, b"absent-value")


def test_report_keeps_failed_skipped_and_missing_points() -> None:
    report = load_script("campaign-report")
    case = {"index": 1, "profile": {"name": "chat"}}
    plan = {
        "campaign_id": "day-12",
        "deadline": "deadline",
        "cases": [case, {**case, "index": 2}, {**case, "index": 3}],
    }
    rows = [
        {
            "campaign_id": "day-12",
            "case_index": 1,
            "run_id": "real-1-1",
            "job_status": "failed",
            "job_url": "https://gitlab.cifra48.ru/job/1",
            "evidence": {},
        },
        {
            "campaign_id": "day-12",
            "case_index": 2,
            "run_id": "real-1-2",
            "job_status": "success",
            "job_url": "https://gitlab.cifra48.ru/job/2",
            "evidence": {"case.json": {"skip_reason": "deadline"}},
        },
    ]
    summary = report.summarize(plan, rows)
    assert [row["status"] for row in summary["runs"]] == [
        "failed",
        "skipped",
        "missing",
    ]
    assert summary["runs"][0]["kernel_evidence"] == "unavailable"
