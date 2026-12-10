# SPDX-License-Identifier: Apache-2.0
"""Compile a small experiment contract into validated AIPerf schema 2.0."""

from __future__ import annotations

import asyncio
import importlib.metadata
import tomllib
from pathlib import Path
from typing import Any

import aiofiles
import orjson

from aiperf.config import load_config_from_mapping
from cifra48.conversations import conversation_budget, conversation_records
from cifra48.files import content_hash, read_text, write_json
from cifra48.schema import PilotExperiment


async def load_experiment(path: Path) -> PilotExperiment:
    """Load strict TOML or a generated JSON experiment without interpolation."""
    text = await read_text(path)
    data = orjson.loads(text) if path.suffix == ".json" else tomllib.loads(text)
    return PilotExperiment.model_validate(data)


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
                return_dict=False,
            )
        )
        for prompt in experiment.prompts
    ]


def check_context(experiment: PilotExperiment, lengths: list[int]) -> dict[str, Any]:
    """Reserve output and guard tokens against every declared context limit."""
    model = experiment.model
    if len(lengths) != len(experiment.prompts):
        raise ValueError("Token counts must align with prompts")
    available = min(model.model_context, model.engine_context, model.route_context)
    needed = (
        max(
            length + cap
            for length, cap in zip(lengths, experiment.output_lengths, strict=True)
        )
        + model.guard_tokens
    )
    if needed > available:
        raise ValueError(
            f"Context overflow: need {needed} tokens including output and guard; limit {available}"
        )
    return {
        "prompt_tokens": lengths,
        "reserved_output_tokens": experiment.load.output_tokens,
        "output_caps": experiment.output_lengths,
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
                "path": experiment.route.path,
                "type": "chat",
                "streaming": True,
                "timeout": load.timeout,
            },
            "dataset": {
                "type": "file",
                "format": "single_turn",
                "records": [
                    {"text": prompt, "output_length": cap}
                    for prompt, cap in zip(
                        experiment.prompts, experiment.output_lengths, strict=True
                    )
                ],
            },
            "phases": phases,
            "gpu_telemetry": {"enabled": False},
            "server_metrics": {"enabled": False},
            "runtime": {
                "workers": experiment.runtime.workers,
                "record_processors": experiment.runtime.record_processors,
                "ui": "none",
            },
            "artifacts": {
                "dir": str(artifacts),
                "summary": ["json"],
                "records": ["jsonl"],
            },
        },
    }
    if experiment.conversation is not None:
        config["benchmark"]["dataset"] = {
            "type": "file",
            "format": "dag_jsonl",
            "path": str(artifacts.parent / "conversation.dag.jsonl"),
        }
        for phase in phases:
            phase["sessions"] = load.requests + load.warmup_requests
    endpoint = config["benchmark"]["endpoint"]
    if experiment.telemetry is not None:
        telemetry = experiment.telemetry
        config["benchmark"]["gpu_telemetry"] = {
            "enabled": True,
            "collector": "dcgm",
            "urls": [telemetry.dcgm_url],
            "include_default_endpoints": False,
            "raw_export": True,
        }
        config["benchmark"]["server_metrics"] = {
            "enabled": True,
            "urls": telemetry.server_urls,
            "include_inference_endpoints": False,
            "raw_export": True,
            "discovery": {"mode": "disabled"},
            "formats": ["json", "jsonl", "csv"],
        }
    if experiment.route.api_key_env is not None:
        endpoint["api_key"] = "${CIFRA48_ENDPOINT_API_KEY}"
    if load.output_policy == "ignore-eos":
        endpoint["extra"] = {"ignore_eos": True}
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
    await save_plan(experiment, output)
    return experiment


async def save_plan(
    experiment: PilotExperiment,
    output: Path,
    *,
    prompt_lengths: list[int] | None = None,
) -> None:
    """Persist a validated in-memory experiment, including materialized workloads."""
    lengths = (
        prompt_lengths
        if prompt_lengths is not None
        else await asyncio.to_thread(count_prompt_tokens, experiment)
    )
    context = check_context(experiment, lengths)
    output = output.resolve()
    config = compile_config(experiment, output / "aiperf")
    if experiment.conversation is not None:
        context["conversation"] = await asyncio.to_thread(
            conversation_budget, experiment, conversation_records(experiment)
        )
    await asyncio.to_thread(output.mkdir, parents=True, exist_ok=False)
    if experiment.conversation is not None:
        async with aiofiles.open(output / "conversation.dag.jsonl", "wb") as dataset:
            for record in conversation_records(experiment):
                await dataset.write(orjson.dumps(record) + b"\n")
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
            "conversation_dataset_hash": content_hash(conversation_records(experiment))
            if experiment.conversation is not None
            else None,
            "aiperf_config_hash": content_hash(config),
            "route": experiment.route.kind,
            "model_revision": experiment.model.revision,
            "context_preflight": context,
            "execution_scope": "owned-mock"
            if experiment.route.kind == "mock"
            else "endpoint",
            "runtime_verified": False,
        },
    )


async def read_plan(output: Path) -> tuple[PilotExperiment, dict[str, Any]]:
    """Verify saved inputs before either execution or evaluation, including old plans."""
    data = orjson.loads(await read_text(output / "experiment.json"))
    manifest = orjson.loads(await read_text(output / "manifest.json"))
    config = orjson.loads(await read_text(output / "aiperf-config.json"))
    if manifest["experiment_hash"] != content_hash(data) or manifest[
        "aiperf_config_hash"
    ] != content_hash(config):
        raise ValueError("Experiment or AIPerf configuration changed after planning")
    if manifest.get("conversation_dataset_hash") is not None:
        records = [
            orjson.loads(line)
            for line in (
                await read_text(output / "conversation.dag.jsonl")
            ).splitlines()
            if line.strip()
        ]
        if content_hash(records) != manifest["conversation_dataset_hash"]:
            raise ValueError("Conversation dataset changed after planning")
    return PilotExperiment.model_validate(data), config
