# SPDX-License-Identifier: Apache-2.0
"""Join native collector evidence to the fixed stand identity and phase windows."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import aiofiles
import aiohttp
import orjson
from prometheus_client.parser import text_string_to_metric_families

from aiperf.gpu_telemetry.dcgm_collector import is_dcgm_value_available
from cifra48.files import read_text, write_json
from cifra48.schema import PilotExperiment

GPU_FIELDS = (
    "DCGM_FI_DEV_GPU_UTIL",
    "DCGM_FI_DEV_FB_USED",
    "DCGM_FI_DEV_FB_FREE",
    "DCGM_FI_DEV_POWER_USAGE",
    "DCGM_FI_DEV_GPU_TEMP",
    "DCGM_FI_DEV_MEM_COPY_UTIL",
    "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
)
OPTIONAL_GPU_FIELDS = ("DCGM_FI_DEV_XID_ERRORS",)
SERVER_FIELDS = (
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:token_usage",
    "sglang:cache_hit_rate",
)


def samples(text: str) -> list[dict[str, Any]]:
    """Preserve Prometheus labels and unavailable values without numeric coercion."""
    result = []
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            available = (
                is_dcgm_value_available(sample.value)
                if sample.name.startswith("DCGM_")
                else math.isfinite(sample.value)
            )
            result.append(
                {
                    "metric": sample.name,
                    "labels": sample.labels,
                    "value": sample.value if available else None,
                    "source_timestamp": str(sample.timestamp)
                    if sample.timestamp is not None
                    else None,
                    "quality": "observed" if available else "unavailable",
                }
            )
    return result


async def preflight(output: Path, experiment: PilotExperiment) -> None:
    """Check all metrics paths before issuing any inference requests."""
    telemetry = experiment.telemetry
    if telemetry is None:
        return
    results = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=5), trust_env=False
    ) as client:
        for url in [telemetry.dcgm_url, *telemetry.server_urls]:
            result: dict[str, Any] = {
                "endpoint_url": url,
                "status": None,
                "error": None,
            }
            try:
                async with client.get(url, allow_redirects=False) as response:
                    result["status"] = response.status
                    response.raise_for_status()
                    data = samples(await response.text())
                    result["metrics"] = sorted({sample["metric"] for sample in data})
                    if url == telemetry.dcgm_url:
                        result["gpu_uuids"] = sorted(
                            {
                                sample["labels"]["UUID"]
                                for sample in data
                                if sample["labels"].get("UUID")
                            }
                        )
                        if len(result["gpu_uuids"]) != 8:
                            result["error"] = "Expected eight GPU UUIDs"
                    elif not set(SERVER_FIELDS) <= set(result["metrics"]):
                        result["error"] = "Required SGLang metric families missing"
                    if not data:
                        result["error"] = "Empty Prometheus response"
            except (aiohttp.ClientError, TimeoutError, ValueError) as error:
                result["error"] = type(error).__name__
            results.append(result)
    await write_json(output / "telemetry-preflight.json", {"endpoints": results})
    if any(item["error"] or item["status"] != 200 for item in results):
        raise RuntimeError("Telemetry preflight failed; see telemetry-preflight.json")


def phase_gap(timestamps: list[int], start: int, end: int) -> float:
    """Include unobserved phase edges, so late starts and early stops are visible."""
    points = [start, *sorted(t for t in timestamps if start <= t <= end), end]
    return max(b - a for a, b in zip(points, points[1:], strict=False)) / 1e9


async def collect_evidence(output: Path, experiment: PilotExperiment) -> dict[str, Any]:
    """Keep raw data intact; emit labeled samples and explicit endpoint/field coverage."""
    telemetry = experiment.telemetry
    if telemetry is None:
        return {"status": "disabled"}
    issues: list[str] = []
    try:
        stand = orjson.loads(await read_text(output.parent / "stand-before.json"))
        identity = {
            "run_id": stand["run_id"],
            "serving_fingerprint": stand["fingerprint"],
        }
        replicas = stand["replicas"]
        by_url = {replica["metrics_url"]: replica["name"] for replica in replicas}
        by_uuid = {
            uuid: replica["name"]
            for replica in replicas
            for uuid in replica["gpu_uuids"]
        }
        if len(by_uuid) != 8 or set(by_url) != set(telemetry.server_urls):
            raise ValueError("Stand GPU/endpoint mapping is incomplete")
    except (KeyError, ValueError):
        identity, by_url, by_uuid = {}, {}, {}
        issues.append("Missing or incomplete stand identity/GPU UUID mapping")
    try:
        native = orjson.loads(
            await read_text(output / "aiperf/server_metrics_export.json")
        )
        windows = native["summary"]["phase_time_ranges"]
        if not {"warmup", "profiling"} <= windows.keys():
            raise ValueError("Missing phase windows")
    except (KeyError, ValueError):
        windows = {}
        issues.append("Native server-metrics phase windows unavailable")
    expected = [telemetry.dcgm_url, *telemetry.server_urls]
    coverage: dict[str, Any] = {
        url: {
            "successful_scrapes": 0,
            "failed_attempts": 0,
            "timestamps_ns": [],
            "fields": {},
            "parse_errors": 0,
        }
        for url in expected
    }
    summaries: dict[str, dict[str, Any]] = {}
    raw_paths = await asyncio.to_thread(
        lambda: sorted((output / "aiperf/metrics_raw").glob("*.jsonl"))
    )
    async with aiofiles.open(output / "telemetry-series.jsonl", "wb") as series:
        for path in raw_paths:
            async with aiofiles.open(path, "rb") as source:
                async for line in source:
                    try:
                        event = orjson.loads(line)
                    except ValueError:
                        issues.append("Malformed raw scrape event in " + path.name)
                        continue
                    url = event["endpoint_url"]
                    if url not in coverage:
                        issues.append("Unexpected metrics endpoint: " + url)
                        continue
                    state = coverage[url]
                    if event.get("error") or event["status"] != 200:
                        state["failed_attempts"] += 1
                    if event["kind"] != "scrape" or "text" not in event:
                        continue
                    timestamp = event["finished_ns"]
                    try:
                        parsed = samples(event["text"])
                    except ValueError:
                        state["parse_errors"] += 1
                        continue
                    if not parsed:
                        state["parse_errors"] += 1
                        continue
                    state["successful_scrapes"] += 1
                    state["timestamps_ns"].append(timestamp)
                    phases = [
                        phase
                        for phase, window in windows.items()
                        if window["start_ns"] <= timestamp <= window["end_ns"]
                    ]
                    batch = []
                    for sample in parsed:
                        uuid = sample["labels"].get("UUID")
                        replica = (
                            by_uuid.get(uuid)
                            if url == telemetry.dcgm_url
                            else by_url.get(url)
                        )
                        if (
                            url == telemetry.dcgm_url
                            and uuid is not None
                            and uuid not in by_uuid
                        ):
                            issues.append(
                                "Unknown GPU UUID from exporter: " + str(uuid)
                            )
                        field = state["fields"].setdefault(uuid or "backend", {})
                        metric = (
                            sample["metric"].removesuffix("_total")
                            if url == telemetry.dcgm_url
                            else sample["metric"]
                        )
                        field[metric] = field.get(metric, 0) + (
                            sample["value"] is not None
                        )
                        value = sample["value"]
                        if "profiling" in phases and value is not None:
                            key = orjson.dumps(
                                [url, sample["metric"], sample["labels"]],
                                option=orjson.OPT_SORT_KEYS,
                            ).decode()
                            summary = summaries.setdefault(
                                key,
                                {
                                    "endpoint_url": url,
                                    "replica": replica,
                                    "gpu_uuid": uuid,
                                    "metric": sample["metric"],
                                    "labels": sample["labels"],
                                    "samples": 0,
                                    "first": value,
                                    "last": value,
                                    "min": value,
                                    "max": value,
                                    "sum": 0.0,
                                    "counter_resets": 0,
                                },
                            )
                            if (
                                sample["metric"].endswith("_total")
                                and value < summary["last"]
                            ):
                                summary["counter_resets"] += 1
                            summary.update(
                                samples=summary["samples"] + 1,
                                last=value,
                                min=min(summary["min"], value),
                                max=max(summary["max"], value),
                                sum=(summary["sum"] + value)
                                if summary["sum"] is not None
                                and math.isfinite(summary["sum"] + value)
                                else None,
                            )
                        batch.append(
                            orjson.dumps(
                                {
                                    **identity,
                                    "endpoint_url": url,
                                    "timestamp_ns": timestamp,
                                    "scrape_started_ns": event["started_ns"],
                                    "phases": phases,
                                    "replica": replica,
                                    "gpu_uuid": uuid,
                                    **sample,
                                }
                            )
                            + b"\n"
                        )
                    await series.write(b"".join(batch))
    for url, state in coverage.items():
        timestamps = state.pop("timestamps_ns")
        state["phases"] = {}
        for phase, window in windows.items():
            start, end = window["start_ns"], window["end_ns"]
            count = sum(start <= stamp <= end for stamp in timestamps)
            gap = phase_gap(timestamps, start, end)
            state["phases"][phase] = {"scrapes": count, "max_gap_seconds": gap}
            if not count or gap > telemetry.max_gap_seconds:
                issues.append(f"{url}: {phase} collection missing or gap exceeds limit")
        if not timestamps or state["failed_attempts"] or state["parse_errors"]:
            issues.append(url + ": collection unavailable, failed or malformed")
        required = GPU_FIELDS if url == telemetry.dcgm_url else SERVER_FIELDS
        keys = by_uuid if url == telemetry.dcgm_url else ["backend"]
        state["missing_fields"] = {
            key: [
                name for name in required if not state["fields"].get(key, {}).get(name)
            ]
            for key in keys
        }
        if any(state["missing_fields"].values()):
            issues.append(url + ": required fields unavailable; see missing_fields")
        state["incomplete_fields"] = {
            key: [
                name
                for name in required
                if state["fields"].get(key, {}).get(name, 0)
                < state["successful_scrapes"]
            ]
            for key in keys
        }
        if url == telemetry.dcgm_url:
            state["optional_field_coverage"] = {
                key: {
                    name: {
                        "observed_scrapes": state["fields"].get(key, {}).get(name, 0),
                        "status": "observed"
                        if state["fields"].get(key, {}).get(name)
                        else "unavailable",
                    }
                    for name in OPTIONAL_GPU_FIELDS
                }
                for key in keys
            }
        if any(state["incomplete_fields"].values()):
            issues.append(url + ": fields missing from some successful scrapes")
    result = {
        "schema_version": "cifra48-telemetry/v1",
        **identity,
        "status": "partial" if issues else "complete",
        "issues": sorted(set(issues)),
        "phase_windows": windows,
        "max_gap_seconds": telemetry.max_gap_seconds,
        "clock": "benchmark VM wall clock; scrape completion, not exporter sample time",
        "endpoints": coverage,
    }
    await write_json(
        output / "telemetry-summary.json",
        {
            **identity,
            "phase": "profiling",
            "series": [
                {
                    **item,
                    "sample_mean": item["sum"] / item["samples"]
                    if item["sum"] is not None
                    else None,
                }
                for item in summaries.values()
            ],
        },
    )
    await write_json(output / "telemetry-coverage.json", result)
    return result
