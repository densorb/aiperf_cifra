# SPDX-License-Identifier: Apache-2.0
"""Execute one independently bounded campaign case using existing load planners."""

from __future__ import annotations

import asyncio
from pathlib import Path

import orjson

from cifra48.execution import execute_plan
from cifra48.files import read_text, write_json
from cifra48.planning import load_experiment, save_plan
from cifra48.schema import PilotExperiment
from cifra48.suites import EngineeringProfile, materialize_profile


async def campaign_case(source: Path, definition: Path, output: Path) -> int:
    """Materialize one workload and preserve its complete plan before executing it."""
    case = orjson.loads(await read_text(definition))
    base = await load_experiment(source)
    data = base.model_dump()
    data.update(name=f"campaign-{case['index']:04d}", seed=42 + case["repeat"])
    data["load"].update(
        mode=case["mode"],
        concurrency=case["concurrency"],
        rate=case.get("rate"),
        requests=100000,
        duration=case["duration"],
        grace=case["grace"],
        warmup_requests=8,
        timeout=120.0,
        output_policy="ignore-eos",
    )
    data["runtime"].update(
        workers=8,
        record_processors=2,
        wall_timeout=case["duration"] + case["grace"] + 180.0,
    )
    data["slo"].update(
        min_records=1,
        success_fraction=0.99,
        ttft_p95_ms=10000.0,
        latency_p95_ms=120000.0,
    )
    if mode := case["profile"].get("conversation"):
        data["conversation"] = {
            "mode": mode,
            "turns": 4,
            "fanout": 2,
            "think_time_ms": 100,
        }
    profile = EngineeringProfile.model_validate(
        {key: value for key, value in case["profile"].items() if key != "conversation"}
    )
    experiment = await asyncio.to_thread(
        materialize_profile, PilotExperiment.model_validate(data), profile, 8
    )
    await save_plan(experiment, output)
    await write_json(output / "campaign-case.json", case)
    return await execute_plan(output)
