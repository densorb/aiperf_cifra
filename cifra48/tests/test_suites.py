# SPDX-License-Identifier: Apache-2.0
"""Series planning contracts and compatibility with pre-extension evidence."""

import asyncio
from pathlib import Path

import orjson
import pytest

from cifra48.files import content_hash, read_text, write_json
from cifra48.planning import prepare_plan, read_plan
from cifra48.suites import plan_suite, suite_report


async def test_suite_materializes_mixture_and_separate_load_axes(
    tmp_path: Path,
) -> None:
    """A small offline series preserves ratios, seeds, budgets and its unfinished status."""
    definition = tmp_path / "suite.toml"
    await asyncio.to_thread(
        definition.write_text,
        """schema_version = "cifra48-suite/v1"
entries = 4
repetitions = 2
cooldown = 0.0
concurrency = [1, 2]
rates = [1.0]
rate_concurrency = 2
[[profiles]]
name = "mixed"
input_tokens = [16, 32]
output_tokens = [8, 16]
""",
    )
    output = tmp_path / "series"
    await plan_suite(Path("cifra48/experiments/mock-smoke.toml"), definition, output)
    suite = orjson.loads(await read_text(output / "suite.json"))
    assert len(suite["runs"]) == 6
    hashes = set()
    seeds = set()
    for point in suite["runs"]:
        experiment, config = await read_plan(output / point["directory"])
        assert experiment.prompt_output_tokens == [8, 16, 8, 16]
        hashes.add(content_hash(experiment.prompts))
        seeds.add(experiment.seed)
        phase = config["benchmark"]["phases"][-1]
        assert phase.get("rate") == point["rate"]
        assert phase["concurrency"] == point["concurrency"]
    assert len(hashes) == 1
    assert seeds == {42, 43}
    report = await suite_report(output)
    assert all(point["valid_runs"] == 0 for point in report["points"])
    assert all(point["expected_runs"] == 2 for point in report["points"])


async def test_legacy_plan_hash_uses_original_saved_fields(tmp_path: Path) -> None:
    """New model defaults must not invalidate hashes of yesterday's archived pilot."""
    await prepare_plan(Path("cifra48/experiments/mock-smoke.toml"), tmp_path / "plan")
    output = tmp_path / "plan"
    data = orjson.loads(await read_text(output / "experiment.json"))
    for name in ("runtime", "resources", "prompt_output_tokens"):
        data.pop(name)
    data["load"].pop("output_policy")
    for name in ("path", "api_key_env"):
        data["route"].pop(name)
    await write_json(output / "experiment.json", data)
    manifest = orjson.loads(await read_text(output / "manifest.json"))
    manifest["experiment_hash"] = content_hash(data)
    await write_json(output / "manifest.json", manifest)
    experiment, _ = await read_plan(output)
    assert experiment.runtime.workers == 1
    data["seed"] += 1
    await write_json(output / "experiment.json", data)
    with pytest.raises(ValueError, match="changed after planning"):
        await read_plan(output)
