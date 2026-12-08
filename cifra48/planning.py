# SPDX-License-Identifier: Apache-2.0
"""Compile a small experiment contract into validated AIPerf schema 2.0."""

from __future__ import annotations

import asyncio
import importlib.metadata
import tomllib
from pathlib import Path
from typing import Any

from aiperf.config import load_config_from_mapping
from cifra48.files import content_hash, read_text, write_json
from cifra48.schema import PilotExperiment


async def load_experiment(path: Path) -> PilotExperiment:
    """Load strict TOML without interpolation or executable configuration."""
    return PilotExperiment.model_validate(tomllib.loads(await read_text(path)))


def count_prompt_tokens(experiment: PilotExperiment) -> list[int]:
    """Count actual user payloads; real-model plans require a local chat template."""
    if experiment.model.tokenizer == "builtin":
        from aiperf.common.tokenizer import Tokenizer

        tokenizer = Tokenizer.from_pretrained("builtin")
        return [len(tokenizer.encode(prompt)) for prompt in experiment.prompts]

    from transformers import AutoTokenizer

    path = Path(experiment.model.tokenizer)
    if not path.is_dir():
        raise ValueError(f"Local tokenizer directory does not exist: {path}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.chat_template:
        raise ValueError(f"Local tokenizer has no chat template: {path}")
    return [
        len(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        for prompt in experiment.prompts
    ]


def check_context(experiment: PilotExperiment, lengths: list[int]) -> dict[str, Any]:
    """Reserve output and guard tokens against every declared context limit."""
    model = experiment.model
    available = min(model.model_context, model.engine_context, model.route_context)
    needed = max(lengths) + experiment.load.output_tokens + model.guard_tokens
    if needed > available:
        raise ValueError(
            f"Context overflow: need {needed} tokens including output and guard; limit {available}"
        )
    return {
        "prompt_tokens": lengths,
        "reserved_output_tokens": experiment.load.output_tokens,
        "guard_tokens": model.guard_tokens,
        "effective_context_tokens": available,
        "declared_limits_only": True,
        "counting": "mock-bare-text"
        if model.tokenizer == "builtin"
        else "local-chat-template",
    }


def compile_config(experiment: PilotExperiment, artifacts: Path) -> dict[str, Any]:
    """Translate every supported load field into an upstream-validated config."""
    load = experiment.load
    profiling: dict[str, Any] = {
        "name": "profiling",
        "type": load.mode,
        "concurrency": load.concurrency,
        "requests": load.requests,
    }
    if load.rate is not None:
        profiling["rate"] = load.rate
    if load.duration is not None:
        profiling.update(
            duration=load.duration,
            grace_period=30.0 if load.grace is None else load.grace,
        )
    phases: list[dict[str, Any]] = []
    if load.warmup_requests:
        phases.append(
            {
                "name": "warmup",
                "type": "concurrency",
                "exclude_from_results": True,
                "concurrency": load.concurrency,
                "requests": load.warmup_requests,
            }
        )
    phases.append(profiling)
    config = {
        "schema_version": "2.0",
        "random_seed": experiment.seed,
        "benchmark": {
            "model": experiment.model.served_name,
            "tokenizer": {
                "name": experiment.model.tokenizer,
                "apply_chat_template": experiment.model.tokenizer != "builtin",
            },
            "endpoint": {
                "url": experiment.route.url,
                "path": "/v1/chat/completions",
                "type": "chat",
                "streaming": True,
                "timeout": load.timeout,
            },
            "dataset": {
                "type": "file",
                "format": "single_turn",
                "records": [
                    {"text": prompt, "output_length": load.output_tokens}
                    for prompt in experiment.prompts
                ],
            },
            "phases": phases,
            "gpu_telemetry": {"enabled": False},
            "server_metrics": {"enabled": False},
            "runtime": {"workers": 1, "record_processors": 1, "ui": "none"},
            "artifacts": {
                "dir": str(artifacts),
                "summary": ["json"],
                "records": ["jsonl"],
            },
        },
    }
    load_config_from_mapping(config, substitute_env=False)
    return config


async def prepare_plan(
    source: Path, output: Path, *, mock_url: str | None = None
) -> PilotExperiment:
    """Create a new evidence directory; never reuse another run's artifacts."""
    experiment = await load_experiment(source)
    if mock_url is not None:
        data = experiment.model_dump(mode="json")
        data["route"]["url"] = mock_url
        experiment = PilotExperiment.model_validate(data)
    lengths = await asyncio.to_thread(count_prompt_tokens, experiment)
    context = check_context(experiment, lengths)
    output = output.resolve()
    config = compile_config(experiment, output / "aiperf")
    await asyncio.to_thread(output.mkdir, parents=True, exist_ok=False)
    await write_json(output / "experiment.json", experiment.model_dump(mode="json"))
    await write_json(output / "aiperf-config.json", config)
    await write_json(
        output / "manifest.json",
        {
            "schema_version": "cifra48-experiment/v1",
            "aiperf_version": importlib.metadata.version("aiperf"),
            "dependency_lock_hash": content_hash(
                await read_text(Path(__file__).resolve().parent.parent / "uv.lock")
            ),
            "experiment_hash": content_hash(experiment.model_dump(mode="json")),
            "dataset_hash": content_hash(experiment.prompts),
            "aiperf_config_hash": content_hash(config),
            "route": experiment.route.kind,
            "model_revision": experiment.model.revision,
            "context_preflight": context,
            "execution_scope": "mock-only",
            "runtime_verified": False,
        },
    )
    return experiment
