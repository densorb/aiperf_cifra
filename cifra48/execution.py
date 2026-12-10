# SPDX-License-Identifier: Apache-2.0
"""Explicit endpoint execution and an owned mock, with bounded process lifetimes."""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import signal
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiofiles
import aiohttp
import orjson

from aiperf.common.constants import IS_WINDOWS
from cifra48.evaluation import evaluate_directory
from cifra48.files import read_text, write_json
from cifra48.planning import load_experiment, prepare_plan, read_plan
from cifra48.schema import PilotExperiment
from cifra48.telemetry import collect_evidence, preflight


async def stop_process(process: asyncio.subprocess.Process) -> None:
    """Terminate the whole AIPerf service group, escalating after a short drain."""
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        await asyncio.wait_for(process.wait(), timeout=5)
    except TimeoutError:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
    except ProcessLookupError:
        await process.wait()


async def capture_output(process: asyncio.subprocess.Process, path: Path) -> None:
    """Stream process logs to disk instead of retaining a long run in memory."""
    assert process.stdout is not None
    async with aiofiles.open(path, "wb") as output:
        while chunk := await process.stdout.read(65536):
            await output.write(chunk)


async def wait_ready(url: str, process: asyncio.subprocess.Process) -> None:
    """Require the owned mock process to answer health within thirty seconds."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1)) as client:
        while process.returncode is None:
            try:
                async with client.get(url + "/health") as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.1)
    raise RuntimeError(f"Mock process exited before readiness: {process.returncode}")


def free_loopback_port() -> int:
    """Ask the OS for an unused port; startup still checks bind/readiness failures."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def execution_environment(experiment: PilotExperiment) -> dict[str, str]:
    """Ignore ambient AIPerf tuning and inject only the explicitly selected API key."""
    env = os.environ.copy()
    for name in tuple(env):
        if name.startswith(("AIPERF_", "MOCK_SERVER_")) or name in {
            "OPENAI_API_KEY",
            "CIFRA48_ENDPOINT_API_KEY",
        }:
            del env[name]
    if experiment.route.api_key_env is not None:
        secret = os.environ.get(experiment.route.api_key_env)
        if not secret or any(character.isspace() for character in secret):
            raise ValueError(
                "Selected API key environment variable is absent or invalid"
            )
        env.pop(experiment.route.api_key_env, None)
        env["CIFRA48_ENDPOINT_API_KEY"] = secret
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    return env


async def execute_plan(
    output: Path, *, allow_mock: bool = False, mock_error_rate: float | None = None
) -> int:
    """Execute a previously verified plan once, retaining evidence after timeout or signal."""
    if IS_WINDOWS:
        raise ValueError("Endpoint runner requires POSIX process-group support")
    output = output.resolve()
    experiment, config = await read_plan(output)
    if experiment.route.kind == "mock" and not allow_mock:
        raise ValueError("Use the mock command for an owned mock server")
    if config["benchmark"]["artifacts"]["dir"] != str(output / "aiperf"):
        raise ValueError("Plan moved: regenerate it at its execution path")
    if experiment.model.served_name.startswith(
        "REPLACE_"
    ) or experiment.model.revision.startswith("REPLACE_"):
        raise ValueError("Fill model name and pinned revision before execution")
    manifest = orjson.loads(await read_text(output / "manifest.json"))
    if manifest["aiperf_version"] != importlib.metadata.version("aiperf"):
        raise ValueError("AIPerf version differs from the plan; regenerate the plan")
    env = execution_environment(experiment)
    # Exclusive creation also prevents a second runner from overwriting this run.
    async with aiofiles.open(output / "execution.json", "x") as marker:
        await marker.write("{}\n")
    loop = asyncio.get_running_loop()
    interrupted = asyncio.Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        loop.add_signal_handler(sig, interrupted.set)
    process: asyncio.subprocess.Process | None = None
    process_log: asyncio.Task[None] | None = None
    waiters: list[asyncio.Task[Any]] = []
    returncode = -1
    reason: str | None = None
    started = datetime.now(UTC).isoformat()
    cancelled = False
    try:
        await preflight(output, experiment)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "aiperf",
            "profile",
            "--config",
            str(output / "aiperf-config.json"),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            cwd=output,
            start_new_session=True,
        )
        process_log = asyncio.create_task(
            capture_output(process, output / "aiperf.log")
        )
        waiters = [
            asyncio.create_task(process.wait()),
            asyncio.create_task(interrupted.wait()),
        ]
        done, _ = await asyncio.wait(
            waiters,
            timeout=experiment.runtime.wall_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if interrupted.is_set():
            reason = "Runner interrupted by SIGINT or SIGTERM"
        elif not done:
            reason = "AIPerf exceeded the configured wall timeout"
        else:
            returncode = process.returncode if process.returncode is not None else -1
    except asyncio.CancelledError:
        reason = "Runner task was cancelled"
        cancelled = True
    except (OSError, RuntimeError) as error:
        reason = f"AIPerf execution failed: {type(error).__name__}"
    finally:
        if process is not None:
            await stop_process(process)
            if process.returncode is not None:
                returncode = process.returncode
        if process_log is not None:
            await process_log
        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)
        for sig in signals:
            loop.remove_signal_handler(sig)
            signal.signal(sig, previous[sig])
        await write_json(
            output / "execution.json",
            {
                "aiperf_returncode": returncode,
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "aiperf_version": importlib.metadata.version("aiperf"),
                "image_reference": os.environ.get("AIPERF_IMAGE_DIGEST"),
                "mock_error_rate": mock_error_rate,
                "reason": reason,
                "interrupted": interrupted.is_set() or cancelled,
                "wall_timeout": experiment.runtime.wall_timeout,
            },
        )
    telemetry = await collect_evidence(output, experiment)
    verdict = await evaluate_directory(output)
    if cancelled:
        raise asyncio.CancelledError
    return (
        0
        if verdict["product_status"] == "pass"
        and telemetry["status"] in {"disabled", "complete"}
        else 1
    )


async def run_endpoint(source: Path, output: Path) -> int:
    """Prepare and execute one real route; planning alone never makes HTTP requests."""
    experiment = await load_experiment(source)
    if experiment.route.kind == "mock":
        raise ValueError("Use the mock command for an owned mock server")
    execution_environment(experiment)
    await prepare_plan(source, output)
    return await execute_plan(output)


async def run_mock(source: Path, output: Path, *, error_rate: float = 0.0) -> int:
    """Run the real AIPerf CLI against an owned mock, never against a remote VM."""
    if IS_WINDOWS:
        raise ValueError("Mock pilot requires POSIX process-group support")
    experiment = await load_experiment(source)
    if experiment.route.kind != "mock":
        raise ValueError(
            "This pilot executes mock routes only; real routes are plan-only"
        )
    port = await asyncio.to_thread(free_loopback_port)
    url = f"http://127.0.0.1:{port}"
    output = output.resolve()
    await prepare_plan(source, output, mock_url=url)
    root = Path(__file__).resolve().parent.parent
    env = execution_environment(experiment)
    mock_env = {**env, "PYTHONPATH": str(root / "tests") + os.pathsep + str(root)}
    mock = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "aiperf_mock_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ttft",
        "20",
        "--itl",
        "2",
        "--error-rate",
        str(error_rate),
        "--random-seed",
        "42",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=mock_env,
        cwd=output,
        start_new_session=True,
    )
    mock_log = asyncio.create_task(capture_output(mock, output / "mock.log"))
    try:
        await asyncio.wait_for(wait_ready(url, mock), timeout=30)
        return await execute_plan(output, allow_mock=True, mock_error_rate=error_rate)
    except (TimeoutError, OSError, RuntimeError) as error:
        await write_json(
            output / "execution.json",
            {
                "aiperf_returncode": -1,
                "mock_error_rate": error_rate,
                "reason": f"Mock startup failed: {type(error).__name__}",
            },
        )
        await evaluate_directory(output)
        return 1
    finally:
        await stop_process(mock)
        await mock_log
