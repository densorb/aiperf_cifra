# SPDX-License-Identifier: Apache-2.0
"""Read-only root diagnostics for a fixed stand; never changes serving state."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import subprocess
from datetime import UTC, datetime
from typing import Any


def collect(since: str) -> dict[str, Any]:
    """Capture kernel Xids and exact replica lifecycle/log evidence for this time window."""
    if os.geteuid() != 0 or socket.gethostname() != "crl-llm-02":
        raise RuntimeError("Requires root on crl-llm-02")
    datetime.strptime(since, "%Y-%m-%dT%H:%M:%SZ")
    secrets = set()

    def command(args: list[str]) -> dict[str, Any]:
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=45)
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.TimeoutExpired:
            return {
                "returncode": None,
                "error": "diagnostic command timed out; unavailable",
            }

    containers = []
    for name in [
        *[f"qwen38-flash-next-sglang-{index}" for index in range(4)],
        "llm-test-proxy",
        "llm-test-dcgm-exporter",
    ]:
        inspected = command(["docker", "inspect", name])
        row: dict[str, Any] = {
            "name": name,
            "inspect_returncode": inspected["returncode"],
        }
        if inspected["returncode"] == 0:
            data = json.loads(inspected["stdout"])[0]
            for entry in data["Config"].get("Env", []):
                key, _, value = entry.partition("=")
                if (
                    re.search(r"key|token|password|secret|auth", key, re.I)
                    and len(value) >= 4
                ):
                    secrets.add(value)
            row.update(
                id=data["Id"],
                state={
                    key: data["State"].get(key)
                    for key in (
                        "Status",
                        "Running",
                        "OOMKilled",
                        "Dead",
                        "Pid",
                        "ExitCode",
                        "Error",
                        "StartedAt",
                        "FinishedAt",
                    )
                },
                restart_count=data.get("RestartCount"),
                health_status=data["State"].get("Health", {}).get("Status"),
            )
        row["logs"] = command(
            ["docker", "logs", "--timestamps", "--since", since, name]
        )
        containers.append(row)
    result = {
        "schema_version": "cifra48-stand-diagnostics/v1",
        "since": since,
        "collected_at": datetime.now(UTC).isoformat(),
        "containers": containers,
        "kernel": command(
            [
                "journalctl",
                "-k",
                "--since",
                since,
                "--no-pager",
                "--output",
                "short-iso",
            ]
        ),
        "gpu": command(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        ),
    }
    encoded = json.dumps(result, allow_nan=False)
    for secret in sorted(secrets, key=len, reverse=True):
        encoded = encoded.replace(secret, "<redacted>")
    encoded = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1<redacted>", encoded)
    return json.loads(encoded)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True)
    args = parser.parse_args()
    print(json.dumps(await asyncio.to_thread(collect, args.since), allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())
