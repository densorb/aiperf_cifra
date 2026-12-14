# SPDX-License-Identifier: Apache-2.0
"""Campaign continuation, workload context and bounded evidence regression checks."""

import importlib.util
import json
import tomllib
from pathlib import Path

import pytest
from pytest import param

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


def test_resume_keeps_completed_failures_and_only_schedules_unfinished_cases() -> None:
    planner = load_script("campaign-plan")
    cases = [{"index": i} for i in range(1, 5)]
    previous = {
        "campaign_id": "day-12",
        "program": "day",
        "pipeline_id": 12,
        "cases": cases,
        "deadline": "expired",
    }
    cursor = {
        "schema_version": "cifra48-campaign-checkpoint/v1",
        "plan": previous,
        "case_statuses": {
            "1": "succeeded",
            "2": "failed",
            "3": "skipped",
            "4": "missing",
        },
        "image_reference": "pinned-image",
        "serving_fingerprint": "pinned-serving",
    }
    current = {
        **previous,
        "campaign_id": "day-20",
        "pipeline_id": 20,
        "deadline": "new",
    }
    resumed = planner.resume_plan(current, cursor, "pinned-image", "pinned-serving")
    assert resumed["campaign_id"] == "day-12"
    assert resumed["deadline"] == "new" and resumed["pipeline_id"] == 20
    assert resumed["cases"] == cases and resumed["selected_cases"] == [3, 4]
    assert resumed["resume_history"] == [12]
    pipeline = json.loads(planner.render(resumed))
    assert "case-0001" not in pipeline and "case-0002" not in pipeline
    assert "case-0003" in pipeline and "case-0004" in pipeline
    assert "campaign:report" in pipeline
    for image, fingerprint, plan in (
        ("other-image", "pinned-serving", current),
        ("pinned-image", "other-serving", current),
        ("pinned-image", "pinned-serving", {**current, "cases": [{"index": 1}]}),
    ):
        with pytest.raises(ValueError, match="identity changed"):
            planner.resume_plan(plan, cursor, image, fingerprint)
    cursor["case_statuses"] = dict.fromkeys(("1", "2", "3", "4"), "failed")
    finished = planner.resume_plan(current, cursor, "pinned-image", "pinned-serving")
    assert json.loads(planner.render(finished))["stages"] == ["report"]


@pytest.mark.parametrize(
    ("collection_status", "returncode"),
    [param("complete", 0, id="case-findings"), param("partial", 1, id="collection-error")],
)  # fmt: skip
def test_report_generation_succeeds_with_findings_and_retains_all_case_statuses(
    tmp_path: Path, collection_status: str, returncode: int
) -> None:
    reporter = load_script("campaign-report")
    case = {
        "index": 1,
        "group": "matrix",
        "profile": {"name": "chat"},
        "concurrency": 1,
        "rate": None,
    }
    plan = {
        "campaign_id": "day-12",
        "deadline": "deadline",
        "pipeline_id": 12,
        "program": "day",
        "cases": [{**case, "index": i} for i in range(1, 5)],
    }
    (tmp_path / "campaign-plan.json").write_text(json.dumps(plan))
    (tmp_path / "cases").mkdir()
    for index, evidence in (
        (1, {"run/evaluation.json": {"run_status": "valid", "product_status": "pass"}}),
        (2, {"run/evaluation.json": {"run_status": "valid", "product_status": "fail"}}),
        (3, {"case.json": {"skip_reason": "deadline"}}),
    ):
        evidence["ci-validation.json"] = {"run_status": "valid"}
        row = {
            "campaign_id": "day-12",
            "case_index": index,
            "run_id": f"real-1-{index}",
            "job_status": "success",
            "job_url": f"https://gitlab.cifra48.ru/job/{index}",
            "evidence": evidence,
        }
        (tmp_path / "cases" / f"{index}.json").write_text(json.dumps(row))
    assert reporter.report(tmp_path, collection_status) == returncode
    result = json.loads((tmp_path / "campaign-report.json").read_text())
    assert result["campaign_status"] == "completed_with_findings"
    assert result["counts"] == dict.fromkeys(
        ("succeeded", "failed", "skipped", "missing"), 1
    )
    assert "completed_with_findings" in (tmp_path / "campaign-report.md").read_text()
    cursor = tmp_path / "campaign-checkpoint.json"
    assert cursor.is_file() == (collection_status == "complete")
    if cursor.is_file():
        assert json.loads(cursor.read_text())["case_statuses"]["2"] == "failed"
