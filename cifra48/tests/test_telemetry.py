# SPDX-License-Identifier: Apache-2.0
"""Telemetry cannot silently omit a backend, GPU, phase or unavailable value."""

from pathlib import Path

import orjson
import pytest

from cifra48.files import read_text, write_json
from cifra48.planning import compile_config, load_experiment
from cifra48.telemetry import GPU_FIELDS, SERVER_FIELDS, collect_evidence, samples


async def test_compiled_telemetry_uses_only_explicit_endpoints(tmp_path: Path) -> None:
    experiment = await load_experiment(
        Path("cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml")
    )
    config = compile_config(experiment, tmp_path)["benchmark"]
    assert config["server_metrics"]["include_inference_endpoints"] is False
    assert config["server_metrics"]["discovery"]["mode"] == "disabled"
    assert len(config["server_metrics"]["urls"]) == 4
    assert config["gpu_telemetry"]["include_default_endpoints"] is False
    assert config["gpu_telemetry"]["raw_export"] is True


@pytest.mark.parametrize(
    "problem",
    [
        "none",
        "missing-backend",
        "missing-gpu",
        "unsupported",
        "gap",
        "failure",
        "malformed",
    ],
)
async def test_coverage_rejects_incomplete_collection(
    tmp_path: Path, problem: str
) -> None:
    experiment = await load_experiment(
        Path("cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml")
    )
    output = tmp_path / "run"
    raw = output / "aiperf/metrics_raw"
    raw.mkdir(parents=True)
    replicas = [
        {
            "name": f"replica-{index}",
            "metrics_url": url,
            "gpu_uuids": [f"GPU-{index * 2}", f"GPU-{index * 2 + 1}"],
        }
        for index, url in enumerate(experiment.telemetry.server_urls)
    ]
    await write_json(
        tmp_path / "stand-before.json",
        {"run_id": "real-1-2", "fingerprint": "fixed", "replicas": replicas},
    )
    await write_json(
        output / "aiperf/server_metrics_export.json",
        {
            "summary": {
                "phase_time_ranges": {
                    "warmup": {"start_ns": 1000000000, "end_ns": 2000000000},
                    "profiling": {
                        "start_ns": 3000000000,
                        "end_ns": 4000000000 if problem != "gap" else 10000000000,
                    },
                }
            }
        },
    )
    for index, url in enumerate(
        [experiment.telemetry.dcgm_url, *experiment.telemetry.server_urls]
    ):
        if problem == "missing-backend" and index == 4:
            continue
        if index == 0:
            text = "\n".join(
                f'{name}{{gpu="{gpu}",UUID="GPU-{gpu}"}} '
                + (
                    "9.223372036854776e18"
                    if problem == "unsupported" and name == GPU_FIELDS[0]
                    else "42"
                )
                for gpu in range(7 if problem == "missing-gpu" else 8)
                for name in GPU_FIELDS
            )
        else:
            text = "\n".join(f'{name}{{model_name="test"}} 0' for name in SERVER_FIELDS)
        if index == 0:
            text += "\nexporter_self_metric 1\n"
        events = [
            {
                "endpoint_url": url,
                "kind": "scrape",
                "started_ns": stamp - 1000,
                "finished_ns": stamp,
                "status": 200,
                "text": text,
            }
            for stamp in (1500000000, 3500000000)
        ]
        if problem == "failure":
            events.append(
                {
                    "endpoint_url": url,
                    "kind": "scrape",
                    "started_ns": 3600000000,
                    "finished_ns": 3600001000,
                    "status": 503,
                    "error": "ClientResponseError",
                }
            )
        (raw / f"{index}.jsonl").write_bytes(
            b"".join(orjson.dumps(event) + b"\n" for event in events)
        )
    if problem == "malformed":
        (raw / "truncated.jsonl").write_bytes(b'{"unfinished":')
    result = await collect_evidence(output, experiment)
    assert result["status"] == ("complete" if problem == "none" else "partial")
    assert result["run_id"] == "real-1-2"
    if problem == "none":
        endpoint = result["endpoints"][experiment.telemetry.dcgm_url]
        assert endpoint["optional_field_coverage"]["GPU-0"][
            "DCGM_FI_DEV_XID_ERRORS"
        ] == {
            "observed_scrapes": 0,
            "status": "unavailable",
        }
        rows = [
            orjson.loads(line)
            for line in (
                await read_text(output / "telemetry-series.jsonl")
            ).splitlines()
        ]
        assert {row["phases"][0] for row in rows} == {"warmup", "profiling"}
        assert {row["gpu_uuid"] for row in rows if row["gpu_uuid"]} == {
            f"GPU-{gpu}" for gpu in range(8)
        }
        assert all(
            row["replica"] is not None
            for row in rows
            if row["metric"] != "exporter_self_metric"
        )


def test_unavailable_values_stay_null_and_observed_zero_stays_zero() -> None:
    result = samples(
        'DCGM_FI_DEV_GPU_UTIL{gpu="0"} NaN\nDCGM_FI_DEV_GPU_UTIL{gpu="1"} 9.223372036854776e18\nDCGM_FI_DEV_GPU_UTIL{gpu="2"} 0\n'
    )
    assert [item["value"] for item in result] == [None, None, 0.0]
    assert [item["quality"] for item in result] == [
        "unavailable",
        "unavailable",
        "observed",
    ]
