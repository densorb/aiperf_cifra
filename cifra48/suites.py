# SPDX-License-Identifier: Apache-2.0
"""Materialized engineering workloads and sequential, repeatable load series."""

from __future__ import annotations

import asyncio
import random
import statistics
import tomllib
from pathlib import Path
from typing import Any, Literal, Self

import aiofiles
import orjson
from pydantic import ConfigDict, Field, model_validator

from aiperf.common import random_generator as rng
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.tokenizer import Tokenizer
from aiperf.dataset.generator.prompt import PromptGenerator
from cifra48.evaluation import evaluate_directory
from cifra48.execution import execute_plan
from cifra48.files import content_hash, read_text, write_json
from cifra48.planning import (
    check_context,
    count_prompt_tokens,
    load_experiment,
    read_plan,
    save_plan,
)
from cifra48.schema import PilotExperiment


class EngineeringProfile(AIPerfBaseModel):
    """A cyclic list of input-body token targets and corresponding output caps."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9_-]{0,40}$", description="Profile label."
    )
    input_tokens: list[int] = Field(
        min_length=1, description="Body token targets, excluding chat template."
    )
    output_tokens: list[int] = Field(
        min_length=1, description="Output caps aligned with body targets."
    )

    @model_validator(mode="after")
    def validate_pairs(self) -> Self:
        """Preserve mixed-workload ratios; reject invalid or unpaired lengths."""
        if (
            len(self.input_tokens) != len(self.output_tokens)
            or min(self.input_tokens + self.output_tokens) <= 0
        ):
            raise ValueError("Profile lengths must be positive and aligned")
        return self


class LoadSuite(AIPerfBaseModel):
    """Independent concurrency and RPS experiments; no implicit Cartesian coupling."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal["cifra48-suite/v1"] = Field(
        description="Suite contract version."
    )
    entries: int = Field(
        default=32,
        gt=0,
        le=10000,
        description="Materialized corpus entries per profile.",
    )
    repetitions: int = Field(
        default=3, gt=0, le=20, description="Independent runs per load point."
    )
    cooldown: float = Field(
        default=30.0, ge=0, description="Seconds between runs, outside measured phases."
    )
    concurrency: list[int] = Field(description="Closed-loop concurrency points.")
    rates: list[float] = Field(
        default_factory=list, description="Separate target-RPS points."
    )
    rate_mode: Literal["constant", "poisson"] = Field(
        default="poisson", description="Arrival distribution for RPS points."
    )
    rate_concurrency: int = Field(
        default=64, gt=0, le=256, description="Explicit inflight cap for RPS runs."
    )
    profiles: list[EngineeringProfile] = Field(
        min_length=1, description="Token-shaped synthetic workloads."
    )

    @model_validator(mode="after")
    def validate_points(self) -> Self:
        """Reject duplicate points and mixtures whose ratios cannot be represented exactly."""
        if not self.concurrency and not self.rates:
            raise ValueError("Suite requires concurrency or RPS points")
        if any(not 0 < value <= 256 for value in self.concurrency) or any(
            value <= 0 for value in self.rates
        ):
            raise ValueError("Suite load points are out of range")
        if len(set(self.concurrency)) != len(self.concurrency) or len(
            set(self.rates)
        ) != len(self.rates):
            raise ValueError("Suite load points must be unique")
        if len({profile.name for profile in self.profiles}) != len(self.profiles):
            raise ValueError("Suite profile names must be unique")
        if any(self.entries % len(profile.input_tokens) for profile in self.profiles):
            raise ValueError(
                "entries must be divisible by each profile's mixture length"
            )
        return self


def materialize_profile(
    base: PilotExperiment, profile: EngineeringProfile, entries: int
) -> PilotExperiment:
    """Use upstream's seeded corpus generator, then preflight actual chat-template counts."""
    if base.model.tokenizer != "builtin" and not Path(base.model.tokenizer).is_dir():
        raise ValueError(
            "Engineering profiles require an existing local tokenizer directory"
        )
    limit = min(
        base.model.model_context, base.model.engine_context, base.model.route_context
    )
    if any(
        body + cap + base.model.guard_tokens > limit
        for body, cap in zip(profile.input_tokens, profile.output_tokens, strict=True)
    ):
        raise ValueError(
            "Context overflow in engineering profile before materialization"
        )
    rng.reset()
    rng.init(base.seed)
    tokenizer = Tokenizer.from_pretrained(base.model.tokenizer)
    generator = PromptGenerator(prompts=None, prefix_prompts=None, tokenizer=tokenizer)
    prompts = [
        generator.generate(
            mean=profile.input_tokens[i % len(profile.input_tokens)],
            stddev=0,
            exact_length=True,
        )
        for i in range(entries)
    ]
    data = base.model_dump()
    data.update(
        prompts=prompts,
        prompt_output_tokens=[
            profile.output_tokens[i % len(profile.output_tokens)]
            for i in range(entries)
        ],
    )
    data["load"]["output_tokens"] = max(profile.output_tokens)
    return PilotExperiment.model_validate(data)


async def plan_suite(source: Path, definition: Path, output: Path) -> None:
    """Materialize all datasets and plans without contacting any inference endpoint."""
    base = await load_experiment(source)
    suite = LoadSuite.model_validate(tomllib.loads(await read_text(definition)))
    output = output.resolve()
    # Validate all profile budgets before creating any run directories.
    prepared = []
    for profile in suite.profiles:
        experiment = await asyncio.to_thread(
            materialize_profile, base, profile, suite.entries
        )
        lengths = await asyncio.to_thread(count_prompt_tokens, experiment)
        check_context(experiment, lengths)
        prepared.append((profile, experiment, lengths))
    await asyncio.to_thread(output.mkdir, parents=True, exist_ok=False)
    points = []
    loads = [("concurrency", concurrency, None) for concurrency in suite.concurrency]
    loads += [(suite.rate_mode, suite.rate_concurrency, rate) for rate in suite.rates]
    for repeat in range(1, suite.repetitions + 1):
        block = [
            (profile, experiment, lengths, mode, concurrency, rate)
            for profile, experiment, lengths in prepared
            for mode, concurrency, rate in loads
        ]
        random.Random(base.seed + repeat - 1).shuffle(block)
        for profile, experiment, lengths, mode, concurrency, rate in block:
            run_id = f"run-{len(points) + 1:04d}"
            data = experiment.model_dump()
            data["name"] = f"{profile.name}-{run_id}"
            data["seed"] = base.seed + repeat - 1
            data["load"].update(mode=mode, concurrency=concurrency, rate=rate)
            point = PilotExperiment.model_validate(data)
            await save_plan(point, output / run_id, prompt_lengths=lengths)
            points.append(
                {
                    "directory": run_id,
                    "profile": profile.name,
                    "mode": mode,
                    "concurrency": concurrency,
                    "rate": rate,
                    "repeat": repeat,
                    "experiment_hash": content_hash(point.model_dump(mode="json")),
                }
            )
    await write_json(
        output / "suite.json",
        {
            "schema_version": "cifra48-suite-plan/v1",
            "definition": suite.model_dump(mode="json"),
            "runs": points,
            "model": base.model.model_dump(mode="json"),
            "route": base.route.model_dump(mode="json"),
            "resources": base.resources.model_dump(mode="json")
            if base.resources
            else None,
            "scope": "engineering token-shaped synthetic corpus; repeated corpus, uncontrolled prefix-cache reuse; not task quality",
        },
    )


async def suite_report(output: Path) -> dict[str, Any]:
    """Keep per-run percentiles separate and show their spread, without pooling p95s."""
    suite = orjson.loads(await read_text(output / "suite.json"))
    groups: dict[tuple, list[dict[str, Any]]] = {}
    rows = []
    for point in suite["runs"]:
        directory = output / point["directory"]
        # Only numeric run directory names created by the planner may be read.
        if directory.parent != output or not point["directory"].startswith("run-"):
            raise ValueError("Invalid suite run directory")
        row = dict(point)
        if await asyncio.to_thread((directory / "evaluation.json").is_file):
            experiment, _ = await read_plan(directory)
            if (
                content_hash(experiment.model_dump(mode="json"))
                != point["experiment_hash"]
            ):
                raise ValueError("Suite experiment identity changed")
            row["evaluation"] = await evaluate_directory(directory)
        else:
            row["evaluation"] = {
                "run_status": "missing",
                "product_status": "not-evaluated",
            }
        rows.append(row)
        key = (point["profile"], point["mode"], point["concurrency"], point["rate"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, runs in groups.items():
        valid = [
            row["evaluation"]
            for row in runs
            if row["evaluation"]["run_status"] == "valid"
        ]
        spread = {}
        for metric in (
            "ttft_p95_ms",
            "request_latency_p95_ms",
            "request_throughput_rps",
            "output_token_throughput_tps",
        ):
            values = [
                verdict[metric] for verdict in valid if verdict.get(metric) is not None
            ]
            spread[metric] = (
                {
                    "min": min(values),
                    "median": statistics.median(values),
                    "max": max(values),
                }
                if values
                else None
            )
        summaries.append(
            {
                "profile": key[0],
                "mode": key[1],
                "concurrency": key[2],
                "rate": key[3],
                "expected_runs": len(runs),
                "valid_runs": len(valid),
                "passed_runs": sum(
                    verdict["product_status"] == "pass" for verdict in valid
                ),
                "per_run_metric_spread": spread,
            }
        )
    report = {
        "schema_version": "cifra48-suite-report/v1",
        "scope": suite["scope"],
        "model": suite["model"],
        "route": suite["route"],
        "declared_resources": suite["resources"],
        "runs": rows,
        "points": summaries,
    }
    await write_json(output / "suite-report.json", report)
    lines = [
        "# Load series",
        "",
        "Each row reports separate repetitions; percentile medians are not pooled request percentiles.",
        "",
        "| Profile | Mode | Inflight cap | Target RPS | Valid / planned | SLO pass | Median RPS |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for point in summaries:
        throughput = point["per_run_metric_spread"]["request_throughput_rps"]
        rps = f"{throughput['median']:.3f}" if throughput else "—"
        lines.append(
            f"| {point['profile']} | {point['mode']} | {point['concurrency']} | {point['rate']} | {point['valid_runs']} / {point['expected_runs']} | {point['passed_runs']} | {rps} |"
        )
    async with aiofiles.open(output / "suite-report.md", "w") as file:
        await file.write("\n".join(lines) + "\n")
    return report


async def run_suite(output: Path) -> int:
    """Execute prepared runs sequentially, stop on invalid evidence, and preserve partial reports."""
    output = output.resolve()
    suite = orjson.loads(await read_text(output / "suite.json"))
    # Check every point before sending the first request.
    for point in suite["runs"]:
        directory = output / point["directory"]
        if directory.parent != output or not point["directory"].startswith("run-"):
            raise ValueError("Invalid suite run directory")
        experiment, _ = await read_plan(directory)
        if experiment.route.kind == "mock":
            raise ValueError(
                "Suite execution requires an endpoint route; use mock for offline smoke"
            )
        if content_hash(experiment.model_dump(mode="json")) != point["experiment_hash"]:
            raise ValueError("Suite experiment identity changed")
        if await asyncio.to_thread((directory / "execution.json").exists):
            raise ValueError(
                "Suite already started; create a new plan rather than overwriting results"
            )
    failed = False
    try:
        for index, point in enumerate(suite["runs"]):
            directory = output / point["directory"]
            print(
                f"Running {point['directory']}: {point['profile']} {point['mode']} repeat {point['repeat']}",
                flush=True,
            )
            failed |= bool(await execute_plan(directory))
            await suite_report(output)
            verdict = orjson.loads(await read_text(directory / "evaluation.json"))
            if verdict["run_status"] != "valid":
                break
            if index + 1 < len(suite["runs"]):
                await asyncio.sleep(suite["definition"]["cooldown"])
    finally:
        await suite_report(output)
    return 1 if failed else 0
