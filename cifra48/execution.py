# SPDX-License-Identifier: Apache-2.0
"""Bounded local mock execution with process cleanup and immutable run evidence."""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import signal
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

import aiofiles
import aiohttp

from aiperf.common.constants import IS_WINDOWS
from cifra48.evaluation import evaluate_directory
from cifra48.files import write_json
from cifra48.planning import load_experiment, prepare_plan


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
    env = os.environ.copy()
    for name in tuple(env):
        if name.startswith(("AIPERF_", "MOCK_SERVER_")) or name == "OPENAI_API_KEY":
            del env[name]
    env["PYTHONPATH"] = str(root)
    env.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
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
    returncode = -1
    reason: str | None = None
    started = datetime.now(UTC).isoformat()
    try:
        await asyncio.wait_for(wait_ready(url, mock), timeout=30)
        command = [
            sys.executable,
            "-m",
            "aiperf",
            "profile",
            "--config",
            str(output / "aiperf-config.json"),
        ]
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            cwd=output,
            start_new_session=True,
        )
        process_log = asyncio.create_task(
            capture_output(process, output / "aiperf.log")
        )
        try:
            returncode = await asyncio.wait_for(process.wait(), timeout=180)
        finally:
            await stop_process(process)
            await process_log
    except (TimeoutError, OSError, RuntimeError) as error:
        reason = f"Mock pilot did not finish: {type(error).__name__}"
    finally:
        await stop_process(mock)
        await mock_log
        await write_json(
            output / "execution.json",
            {
                "aiperf_returncode": returncode,
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "aiperf_version": importlib.metadata.version("aiperf"),
                "image_reference": os.environ.get("AIPERF_IMAGE_DIGEST"),
                "mock_error_rate": error_rate,
                "reason": reason,
            },
        )
    verdict = await evaluate_directory(output)
    return (
        0
        if verdict["run_status"] == "valid" and verdict["product_status"] == "pass"
        else 1
    )
