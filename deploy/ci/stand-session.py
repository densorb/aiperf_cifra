# SPDX-License-Identifier: Apache-2.0
"""Node-side fixed-profile metadata/lease boundary for the first real CI smoke.

Uses the installed standctl lease API; never deploys or switches a model.
Blocking host operations run behind the async CLI boundary.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import io
import json
import os
import pwd
import re
import socket
import subprocess
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PROFILE = "sglang/qwen3.8-flash-next/base"
FINGERPRINT = "sha256:183683657b2d91ea85e82742b91a394ec9e678f13cbd613b5b317ebfba8e6d2e"
REVISION = "236dfdf285828023ca3bcd3f37366c58a3469b13"
ENGINE = "lmsysorg/sglang@sha256:06e4f2ed21afde4ff513cda65070124e727ba23ccaeff7712b8c40e1097d611f"
EXPORTER_IMAGE = "nvcr.io/nvidia/k8s/dcgm-exporter@sha256:e9030b4fca0c8f110032f3b151b030e7e9db56604b407cf79631e1a3218b35e0"
EXPORTER_IMAGES = frozenset(
    f"{source}@{EXPORTER_IMAGE.split('@', 1)[1]}"
    for source in (
        "nvcr.io/nvidia/k8s/dcgm-exporter",
        "mirror.gcr.io/nvidia/dcgm-exporter",
        "dh-mirror.gitverse.ru/nvidia/dcgm-exporter",
    )
)
STATE = Path("/var/lib/llm-test-stand/state.json")
ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
)


def state() -> dict[str, Any]:
    return json.loads(STATE.read_text())


def argument(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args else None


def become_runner() -> None:
    """Keep stand state ownership identical to ordinary shell-runner jobs."""
    account = pwd.getpwnam("gitlab-runner")
    os.initgroups(account.pw_name, account.pw_gid)
    os.setgid(account.pw_gid)
    os.setuid(account.pw_uid)


def snapshot() -> dict[str, Any]:
    data = state()
    active = data.get("active", {})
    if (
        active.get("profile_id", active.get("profile")) != PROFILE
        or active.get("topology") != "4x2"
        or active.get("fingerprint") != FINGERPRINT
    ):
        raise RuntimeError("The requested base/4x2 serving fingerprint is not active")
    inventory_result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    inventory = [
        dict(
            zip(
                ("index", "uuid", "model", "driver", "memory_total_mib"),
                (value.strip() for value in row),
                strict=True,
            )
        )
        for row in csv.reader(io.StringIO(inventory_result.stdout))
    ]
    gpu_uuids = {item["index"]: item["uuid"] for item in inventory}
    gpu_uuids.update({item["uuid"]: item["uuid"] for item in inventory})
    replicas = []
    devices = []
    for index in range(4):
        name = f"qwen38-flash-next-sglang-{index}"
        result = subprocess.run(
            ["docker", "inspect", name], capture_output=True, text=True, timeout=10
        )
        if result.returncode:
            raise RuntimeError("Expected serving replica is absent")
        item = json.loads(result.stdout)[0]
        if (
            item["State"].get("Health", {}).get("Status") != "healthy"
            or item["Config"]["Image"] != ENGINE
        ):
            raise RuntimeError("Serving replica is unhealthy or has the wrong image")
        args = item["Config"].get("Cmd") or []
        if (
            argument(args, "--revision") != REVISION
            or argument(args, "--served-model-name") != "qwen3.8-flash-next"
            or argument(args, "--context-length") != "262144"
            or "--speculative-algorithm" in args
            or "--enable-metrics" not in args
        ):
            raise RuntimeError(
                "Replica model/context/base arguments differ from the smoke contract"
            )
        gpu = [
            device
            for request in item["HostConfig"].get("DeviceRequests", [])
            for device in request.get("DeviceIDs", [])
        ]
        if len(gpu) != 2:
            raise RuntimeError("Each serving replica must reserve two GPUs")
        devices.extend(gpu)
        port = 8001 + index
        if item["NetworkSettings"]["Ports"].get("8000/tcp") != [
            {"HostIp": "10.200.241.26", "HostPort": str(port)}
        ]:
            raise RuntimeError(
                "Replica metrics binding differs from the fixed contract"
            )
        replicas.append(
            {
                "name": name,
                "id": item["Id"],
                "started_at": item["State"]["StartedAt"],
                "image_id": item["Image"],
                "image": item["Config"]["Image"],
                "gpu_ids": gpu,
                "gpu_uuids": [gpu_uuids[device] for device in gpu],
                "metrics_url": f"http://10.200.241.26:{port}/metrics",
            }
        )
    if len(set(devices)) != 8:
        raise RuntimeError("Serving replicas do not cover eight distinct GPUs")
    exporter_result = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{json .Config.Image}} {{.Id}} {{.State.Status}} {{.State.StartedAt}}",
            "llm-test-dcgm-exporter",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    exporter = exporter_metadata(exporter_result.stdout)
    return {
        "captured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": PROFILE,
        "topology": "4x2",
        "fingerprint": FINGERPRINT,
        "model_revision": REVISION,
        "context": 262144,
        "replicas": replicas,
        "gpu_inventory": inventory,
        "exporter": exporter,
        "active": active,
        "mode": data["mode"],
    }


def exporter_metadata(text: str) -> dict[str, str]:
    """Validate pinned exporter identity across approved mirrors, retaining its source."""
    image, container_id, status, started_at = text.strip().split()
    image = json.loads(image)
    if image not in EXPORTER_IMAGES or status != "running":
        raise RuntimeError(
            "Pinned telemetry exporter is not running; deploy/check it through the stand pipeline"
        )
    return {"image": image, "container_id": container_id, "started_at": started_at}


def export_tokenizer() -> None:
    root = (
        Path(
            "/opt/llm_models/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots"
        )
        / REVISION
    )
    files = {
        name: (root / name).read_bytes() for name in ASSETS if (root / name).is_file()
    }
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise RuntimeError("Pinned local tokenizer files are incomplete")
    manifest = {
        "revision": REVISION,
        "sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    files["tokenizer-manifest.json"] = json.dumps(manifest).encode()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.mode = 0o644
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def operate(args: argparse.Namespace) -> None:
    if socket.gethostname() != "crl-llm-02" or os.geteuid() != 0:
        raise RuntimeError("Requires root on the fixed dev stand")
    sys.path.insert(0, "/opt/llm-test-stand")
    if args.operation == "tokenizer":
        export_tokenizer()
        return
    become_runner()
    if not re.fullmatch(r"real-[0-9]+-[0-9]+", args.run_id):
        raise RuntimeError("Invalid CI run ID")
    from scripts.standlib.lease import command_lease_acquire, command_lease_release

    if args.operation == "acquire":
        if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
            raise RuntimeError("Missing CI source commit")
        before = snapshot()
        if before["mode"] != "available":
            raise RuntimeError("Stand must be available before the CI lease")
        os.environ.update(
            CI_PIPELINE_ID=args.run_id.split("-")[1],
            CI_JOB_ID=args.run_id.split("-")[2],
            CI_COMMIT_SHA=args.commit,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            command_lease_acquire(
                SimpleNamespace(
                    owner=args.run_id,
                    reason="AIPerf fixed base/4x2 smoke",
                    expires_at=(datetime.now(UTC) + timedelta(minutes=35)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    expect_fingerprint=FINGERPRINT,
                )
            )
        lease_id = state()["reservation"]["lease_id"]
        try:
            before = snapshot()
        except Exception:
            with contextlib.redirect_stdout(io.StringIO()):
                command_lease_release(SimpleNamespace(lease_id=lease_id))
            raise
        before.update(lease_id=lease_id, run_id=args.run_id)
        print(json.dumps(before))
    else:
        reservation = state().get("reservation") or {}
        if reservation.get("reserved_by") != args.run_id or (
            args.lease_id and reservation.get("lease_id") != args.lease_id
        ):
            raise RuntimeError("Reservation does not belong to this CI run")
        lease_id = reservation["lease_id"]
        # Release even when metadata collection detects a crashed replica.
        try:
            after = snapshot()
        except RuntimeError as error:
            after = {"error": str(error)}
        with contextlib.redirect_stdout(io.StringIO()):
            command_lease_release(SimpleNamespace(lease_id=lease_id))
        after.update(
            lease_released=True,
            lease_id=lease_id,
            run_id=args.run_id,
            mode_after_release=state()["mode"],
        )
        print(json.dumps(after))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("acquire", "release", "tokenizer"))
    parser.add_argument("run_id", nargs="?", default="")
    parser.add_argument("--commit", default="")
    parser.add_argument("--lease-id", default="")
    await asyncio.to_thread(operate, parser.parse_args())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (RuntimeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
