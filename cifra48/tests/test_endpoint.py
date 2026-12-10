# SPDX-License-Identifier: Apache-2.0
"""Real CLI execution against an owned HTTP endpoint, without the LLM stand."""

import asyncio
import os
import signal
from pathlib import Path

import aiofiles
import orjson
import pytest
from aiohttp import web
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from cifra48.execution import execute_plan, run_endpoint
from cifra48.files import read_text, write_json
from cifra48.planning import (
    check_context,
    count_prompt_tokens,
    load_experiment,
    prepare_plan,
)
from cifra48.schema import PilotExperiment
from cifra48.suites import plan_suite, run_suite


def save_tokenizer(path: Path) -> None:
    """Create an entirely local tokenizer with a minimal chat template."""
    backend = Tokenizer(
        models.WordLevel({"unknown": 0, "one": 1, "two": 2}, unk_token="unknown")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="unknown")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    )
    tokenizer.save_pretrained(path)


@pytest.mark.parametrize(
    ("prompt", "expected_tokens", "overflows"),
    [
        pytest.param("one two", 2, False, id="within-context"),
        pytest.param("one two one two one two one", 7, True, id="context-overflow"),
    ],
)
async def test_local_chat_token_count_enforces_context_budget(
    tmp_path: Path, prompt: str, expected_tokens: int, overflows: bool
) -> None:
    """Count token IDs rather than fields in a Transformers BatchEncoding."""
    tokenizer_path = tmp_path / "tokenizer"
    await asyncio.to_thread(save_tokenizer, tokenizer_path)
    base = await load_experiment(Path("cifra48/experiments/mock-smoke.toml"))
    data = base.model_dump()
    data["prompts"] = [prompt]
    data["model"].update(
        tokenizer=str(tokenizer_path),
        model_context=12,
        engine_context=12,
        route_context=12,
        guard_tokens=1,
    )
    data["load"]["output_tokens"] = 8
    experiment = PilotExperiment.model_validate(data)
    lengths = await asyncio.to_thread(count_prompt_tokens, experiment)
    assert lengths == [expected_tokens]
    if overflows:
        with pytest.raises(ValueError, match="Context overflow"):
            check_context(experiment, lengths)
    else:
        assert check_context(experiment, lengths)["prompt_tokens"] == [expected_tokens]


@pytest.mark.parametrize("stop", [None, "timeout", "signal"])
async def test_endpoint_auth_series_and_stop_preserve_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str | None
) -> None:
    """Check actual Bearer delivery and exports, or bounded cancellation during startup."""
    token = "cifra48-test-credential-never-export"
    received = []

    async def chat(request: web.Request) -> web.StreamResponse:
        assert request.headers.get("Authorization") == f"Bearer {token}"
        received.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for text in ("one ", "two"):
            await asyncio.sleep(0.02)
            chunk = {
                "id": "test",
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                ],
            }
            await response.write(b"data: " + orjson.dumps(chunk) + b"\n\n")
        await response.write(
            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    application = web.Application()
    application.router.add_post("/api/chat", chat)
    runner = web.AppRunner(application)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    tokenizer_path = tmp_path / "tokenizer"
    await asyncio.to_thread(save_tokenizer, tokenizer_path)
    base = await load_experiment(Path("cifra48/experiments/mock-smoke.toml"))
    data = base.model_dump(mode="json")
    data["model"]["tokenizer"] = str(tokenizer_path)
    data["route"] = {
        "kind": "direct",
        "url": f"http://127.0.0.1:{port}",
        "path": "/api/chat",
        "api_key_env": "BENCHMARK_TEST_KEY",
    }
    if stop == "timeout":
        data["runtime"]["wall_timeout"] = 0.05
    source = tmp_path / "experiment.json"
    output = tmp_path / "run"
    await write_json(source, data)
    monkeypatch.setenv("BENCHMARK_TEST_KEY", token)
    try:
        task = asyncio.create_task(run_endpoint(source, output))
        if stop == "signal":
            async with asyncio.timeout(30):
                while not (output / "aiperf.log").exists():
                    await asyncio.sleep(0.01)
            os.kill(os.getpid(), signal.SIGTERM)
        assert await task == int(stop is not None)
        if stop is None:
            definition = tmp_path / "suite.toml"
            async with aiofiles.open(definition, "w") as file:
                await file.write("""schema_version = "cifra48-suite/v1"
entries = 2
repetitions = 1
cooldown = 0.0
concurrency = [1]
rates = [100.0]
rate_concurrency = 2
[[profiles]]
name = "test"
input_tokens = [8]
output_tokens = [16]
""")
            await plan_suite(source, definition, tmp_path / "series")
            assert await run_suite(tmp_path / "series") == 0
            report = orjson.loads(
                await read_text(tmp_path / "series/suite-report.json")
            )
            assert all(point["passed_runs"] == 1 for point in report["points"])
    finally:
        await runner.cleanup()
    verdict = orjson.loads(await read_text(output / "evaluation.json"))
    execution = orjson.loads(await read_text(output / "execution.json"))
    if stop is not None:
        assert verdict["run_status"] == "invalid"
        assert ("wall timeout" if stop == "timeout" else "interrupted") in execution[
            "reason"
        ]
    else:
        assert verdict["product_status"] == "pass", verdict
        assert len(received) == 30
        assert verdict["request_throughput_rps"] > 0
        assert all(request["model"] == base.model.served_name for request in received)
    for path in await asyncio.to_thread(lambda: list(tmp_path.rglob("*"))):
        if await asyncio.to_thread(path.is_file):
            assert token not in await read_text(path), (
                f"Credential leaked to {path.name}"
            )
    with pytest.raises(FileExistsError):
        await execute_plan(output)


async def test_missing_auth_does_not_start_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent selected secret must be detected before any inference request."""
    experiment = await load_experiment(Path("cifra48/experiments/mock-smoke.toml"))
    data = experiment.model_dump()
    data["route"]["api_key_env"] = "ABSENT_CIFRA48_TEST_KEY"
    source = tmp_path / "source.json"
    await write_json(source, data)
    await prepare_plan(source, tmp_path / "plan")
    monkeypatch.delenv("ABSENT_CIFRA48_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="absent or invalid"):
        await execute_plan(tmp_path / "plan", allow_mock=True)
    assert not (tmp_path / "plan/execution.json").exists()
