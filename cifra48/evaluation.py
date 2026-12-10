# SPDX-License-Identifier: Apache-2.0
"""Evaluate completeness separately from the service's pilot SLO outcome."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import aiofiles
import orjson

from cifra48.files import read_text, write_json
from cifra48.planning import read_plan
from cifra48.schema import PilotExperiment


def metric_value(record: dict[str, Any], name: str) -> float:
    """Require a finite nonnegative latency in the export's display unit (ms)."""
    metric = record.get("metrics", {}).get(name, {})
    value = metric.get("value")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or metric.get("unit") != "ms"
    ):
        raise ValueError(f"Missing or invalid {name} metric in profiling record")
    return float(value)


def percentile(values: list[float], quantile: float) -> float | None:
    """Linear interpolation over successful request observations, not run percentiles."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def aggregate_value(summary: dict[str, Any], name: str, unit: str) -> float | None:
    """Preserve upstream aggregate semantics; unavailable measurements stay null."""
    metric = summary.get(name, {})
    value = metric.get("avg") if isinstance(metric, dict) else None
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or metric.get("unit") != unit
    ):
        raise ValueError(f"Invalid aggregate metric: {name}")
    return float(value)


def sequence_lengths(records: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Expose achieved token shapes, keeping missing coverage visible."""
    values = []
    for record in records:
        metric = record.get("metrics", {}).get(name)
        if metric is None:
            continue
        value = metric.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or metric.get("unit") != "tokens"
        ):
            raise ValueError(f"Invalid sequence length metric: {name}")
        values.append(float(value))
    return {
        "observed_requests": len(values),
        "min": min(values) if values else None,
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def profiling_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject malformed records rather than silently discarding an unknown phase."""
    selected = []
    for record in records:
        metadata = record.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("benchmark_phase") not in {
            "warmup",
            "profiling",
        }:
            raise ValueError(
                "Record metadata is missing or has an unknown benchmark phase"
            )
        if not isinstance(record.get("metrics"), dict) or not isinstance(
            metadata.get("was_cancelled"), bool
        ):
            raise ValueError("Record metrics or cancellation marker is missing")
        if record.get("error") is not None and not isinstance(record["error"], dict):
            raise ValueError("Record error must be an object or null")
        if metadata["benchmark_phase"] == "profiling":
            selected.append(record)
    return selected


def population_issues(
    experiment: PilotExperiment,
    summary: dict[str, Any],
    profiling: list[dict[str, Any]],
    successes: list[dict[str, Any]],
) -> list[str]:
    """Cross-check completeness, aggregate counters and unique request identities."""
    issues: list[str] = []
    failed = len(profiling) - len(successes)
    for name, count in (
        ("request_count", len(successes)),
        ("error_request_count", failed),
    ):
        aggregate = summary.get(name)
        actual = aggregate.get("avg") if isinstance(aggregate, dict) else None
        # AIPerf omits counters whose population is empty, including clean-run error counts.
        if aggregate is None and count == 0:
            actual = 0
        if isinstance(actual, bool) or actual != count:
            issues.append(
                f"Summary {name} disagrees with observed records: {actual} vs {count}"
            )
    if summary.get("is_complete") is not True or summary.get("was_cancelled") is True:
        issues.append("AIPerf did not confirm a complete profiling run")
    expected = experiment.load.requests
    if len(profiling) > expected or (
        experiment.load.duration is None and len(profiling) != expected
    ):
        issues.append(
            f"Expected {expected} profiling records; observed {len(profiling)}"
        )
    if not profiling:
        issues.append("No profiling records were exported")
    request_ids = [r.get("metadata", {}).get("x_request_id") for r in profiling]
    if any(not isinstance(rid, str) or not rid for rid in request_ids) or len(
        set(request_ids)
    ) != len(request_ids):
        issues.append("Profiling request IDs are missing or duplicated")
    return issues


def evaluate_records(
    experiment: PilotExperiment,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """A complete failing run is valid+fail; missing evidence cannot pass."""
    profiling = profiling_records(records)
    successes = [
        r
        for r in profiling
        if r.get("error") is None and not r["metadata"]["was_cancelled"]
    ]
    failed = len(profiling) - len(successes)
    issues = population_issues(experiment, summary, profiling, successes)
    ttfts: list[float] = []
    latencies: list[float] = []
    try:
        ttfts = [metric_value(r, "time_to_first_token") for r in successes]
        latencies = [metric_value(r, "request_latency") for r in successes]
    except ValueError as error:
        issues.append(str(error))
    ttft_p95 = percentile(ttfts, 0.95)
    latency_p95 = percentile(latencies, 0.95)
    fraction = len(successes) / len(profiling) if profiling else None
    breaches: list[str] = []
    if len(profiling) < experiment.slo.min_records:
        breaches.append("Insufficient records for the configured pilot SLO")
    if fraction is None or fraction < experiment.slo.success_fraction:
        breaches.append("Successful request fraction is below SLO")
    if ttft_p95 is None or ttft_p95 > experiment.slo.ttft_p95_ms:
        breaches.append("TTFT p95 is unavailable or above SLO")
    if latency_p95 is None or latency_p95 > experiment.slo.latency_p95_ms:
        breaches.append("Request latency p95 is unavailable or above SLO")
    return {
        "schema_version": "cifra48-evaluation/v1",
        "run_status": "invalid" if issues else "valid",
        "product_status": "not-evaluated"
        if issues
        else ("fail" if breaches else "pass"),
        "issues": issues,
        "slo_breaches": breaches,
        "profiling_records": len(profiling),
        "successful_requests": len(successes),
        "failed_or_cancelled_requests": failed,
        "success_fraction": fraction,
        "ttft_p95_ms": ttft_p95,
        "ttft_p99_ms": percentile(ttfts, 0.99),
        "request_latency_p95_ms": latency_p95,
        "request_latency_p99_ms": percentile(latencies, 0.99),
        "request_throughput_rps": aggregate_value(
            summary, "request_throughput", "requests/sec"
        ),
        "output_token_throughput_tps": aggregate_value(
            summary, "output_token_throughput", "tokens/sec"
        ),
        "benchmark_duration_seconds": aggregate_value(
            summary, "benchmark_duration", "sec"
        ),
        "output_policy": experiment.load.output_policy,
        "actual_input_tokens": sequence_lengths(successes, "input_sequence_length"),
        "actual_output_tokens": sequence_lengths(successes, "output_sequence_length"),
        "declared_resources": experiment.resources.model_dump()
        if experiment.resources
        else None,
        "warnings": [
            "Fewer than 1000 successful requests; tail percentiles are exploratory"
        ]
        if len(successes) < 1000
        else [],
        "scope": "engineering synthetic load; workload/configuration specific, no task-quality claim",
    }


async def evaluate_directory(output: Path) -> dict[str, Any]:
    """Always emit a verdict, including malformed or absent export failures."""
    experiment = PilotExperiment.model_validate(
        orjson.loads(await read_text(output / "experiment.json"))
    )
    try:
        await read_plan(output)
        execution = orjson.loads(await read_text(output / "execution.json"))
        if execution.get("aiperf_returncode") not in {0, 1} or execution.get("reason"):
            raise ValueError("AIPerf execution did not finish normally")
        text = await read_text(output / "aiperf/profile_export.jsonl")
        records = [orjson.loads(line) for line in text.splitlines() if line.strip()]
        summary_source = "aiperf-summary"
        try:
            summary = orjson.loads(
                await read_text(output / "aiperf/profile_export_aiperf.json")
            )
        except ValueError:
            observed = profiling_records(records)
            if (
                execution.get("aiperf_returncode") != 1
                or experiment.load.duration is not None
                or len(observed) != experiment.load.requests
                or not all(
                    record.get("error") and not record["metadata"]["was_cancelled"]
                    for record in observed
                )
            ):
                raise
            # All-failure AIPerf runs export error records but deliberately omit the summary.
            summary = {
                "is_complete": True,
                "error_request_count": {"avg": len(observed)},
            }
            summary_source = "complete-error-records; AIPerf summary absent"
        if not isinstance(summary, dict) or any(
            not isinstance(record, dict) for record in records
        ):
            raise ValueError("AIPerf exports have invalid object shapes")
        verdict = evaluate_records(experiment, summary, records)
        verdict["summary_source"] = summary_source
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        verdict = {
            "run_status": "invalid",
            "product_status": "not-evaluated",
            "issues": [str(error)],
        }
    await write_json(output / "evaluation.json", verdict)
    report = (
        f"# {experiment.name}\n\nRun: {verdict['run_status']}\n\n"
        f"Product SLO: {verdict['product_status']}\n\n"
        "Workload-specific synthetic measurements. Inspect validity, observed token lengths and configured SLOs before comparing runs.\n\n"
        "```json\n"
        + orjson.dumps(verdict, option=orjson.OPT_INDENT_2).decode()
        + "\n```\n"
    )
    async with aiofiles.open(output / "report.md", "w") as file:
        await file.write(report)
    return verdict
