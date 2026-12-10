# SPDX-License-Identifier: Apache-2.0
"""Fixed benchmark-VM operations, bounded by a host lock and pinned image."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import grp
import hashlib
import json
import os
import pwd
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path("/opt/aiperf-cifra")
REVISION = "236dfdf285828023ca3bcd3f37366c58a3469b13"
CONTAINER_PREFIX = "aiperf-"


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=30)


def stop(run_id: str) -> None:
    name = CONTAINER_PREFIX + run_id
    result = docker("inspect", name)
    if result.returncode:
        listing = docker("ps", "-a", "--format", "{{.Names}}")
        if listing.returncode or name in listing.stdout.splitlines():
            raise RuntimeError(
                "Cannot inspect benchmark container; keep the stand lease"
            )
        return
    data = json.loads(result.stdout)[0]
    if data["Config"].get("Labels", {}).get("cifra48.run_id") != run_id:
        raise RuntimeError("Refusing to stop a container without this run label")
    if docker("stop", "--time", "15", name).returncode:
        listing = docker("ps", "-a", "--format", "{{.Names}}")
        if listing.returncode or name in listing.stdout.splitlines():
            raise RuntimeError(
                "Could not stop the benchmark container; keep the stand lease"
            )


def install_tokenizer(archive_path: Path) -> Path:
    destination = ROOT / "tokenizers" / REVISION
    destination.parent.mkdir(mode=0o755, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".tokenizer-", dir=destination.parent))
    try:
        with tarfile.open(archive_path) as archive:
            names = set()
            for member in archive:
                if (
                    not member.isfile()
                    or "/" in member.name
                    or member.name.startswith(".")
                    or member.name in names
                    or not 0 < member.size <= 64 * 1024 * 1024
                ):
                    raise RuntimeError("Unsafe tokenizer archive")
                names.add(member.name)
                (staging / member.name).write_bytes(archive.extractfile(member).read())
                (staging / member.name).chmod(0o644)
        manifest = json.loads((staging / "tokenizer-manifest.json").read_text())
        if manifest["revision"] != REVISION or names != set(manifest["sha256"]) | {
            "tokenizer-manifest.json"
        }:
            raise RuntimeError("Tokenizer identity or archive membership mismatch")
        for name, digest in manifest["sha256"].items():
            if hashlib.sha256((staging / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Tokenizer file hash mismatch")
        staging.chmod(0o755)
        if destination.exists():
            if (destination / "tokenizer-manifest.json").read_bytes() != (
                staging / "tokenizer-manifest.json"
            ).read_bytes():
                raise RuntimeError("Pinned tokenizer cache changed")
            for name, digest in manifest["sha256"].items():
                if (
                    hashlib.sha256((destination / name).read_bytes()).hexdigest()
                    != digest
                ):
                    raise RuntimeError("Cached tokenizer file changed")
        else:
            staging.rename(destination)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def api_key(job: Path) -> str:
    text = (job / "endpoint.env").read_text()
    match = re.fullmatch(r"BENCHMARK_API_KEY=([A-Za-z0-9._~+/-]+=*)\n", text)
    if not match:
        raise RuntimeError("Invalid private endpoint credential file")
    return match[1]


def export(run_id: str, job: Path) -> None:
    output = ROOT / "results" / run_id
    key = api_key(job).encode()
    if not output.is_dir():
        raise RuntimeError("No benchmark evidence directory exists")
    for path in output.rglob("*"):
        if path.is_symlink() or path.is_file() and key in path.read_bytes():
            raise RuntimeError("Unsafe evidence blocked; nothing exported")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        archive.add(output, arcname=".")


def execute(args: argparse.Namespace, job: Path) -> int:
    key = api_key(job)
    if not re.fullmatch(
        r"registry\.cifra48\.ru/aiperf-cifra/aiperf-cifra@sha256:[a-f0-9]{64}",
        args.image,
    ):
        raise RuntimeError("A fixed Harbor digest is required")
    active = dict(
        line.split("=", 1)
        for line in (ROOT / "current/release.env").read_text().splitlines()
        if "=" in line
    )
    if (
        active.get("APP_IMAGE") != args.image
        or docker("image", "inspect", args.image).returncode
    ):
        raise RuntimeError("Requested image is not the deployed local image")
    with (ROOT / "benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tokenizer = install_tokenizer(job / "tokenizer.tar")
        output = ROOT / "results" / args.run_id
        output.mkdir(mode=0o2775, exist_ok=False)
        account = pwd.getpwnam("master")
        group = grp.getgrnam("gitlab-runner")
        os.chown(output, account.pw_uid, group.gr_gid)
        shutil.copyfile(job / "stand-before.json", output / "stand-before.json")
        shutil.copyfile(
            tokenizer / "tokenizer-manifest.json", output / "tokenizer-manifest.json"
        )
        experiment = job / "experiment.toml"
        experiment.chmod(0o644)
        command = [
            "docker",
            "run",
            "--rm",
            "--init",
            "--pull=never",
            "--name",
            CONTAINER_PREFIX + args.run_id,
            "--label",
            "cifra48.run_id=" + args.run_id,
            "--cpus",
            "12",
            "--memory",
            "48g",
            "--user",
            f"{account.pw_uid}:{group.gr_gid}",
            "--add-host",
            "llm2.cifra48.ru:10.200.241.26",
            "--env-file",
            str(job / "endpoint.env"),
            "--env",
            "AIPERF_IMAGE_DIGEST=" + args.image,
            "--volume",
            str(tokenizer) + ":/tokenizers/target-model:ro",
            "--volume",
            str(experiment) + ":/experiment.toml:ro",
            "--volume",
            str(output) + ":/results",
            args.image,
            "run",
            "--experiment",
            "/experiment.toml",
            "--output",
            "/results/run",
        ]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        with (output / "host-run.log").open("w") as log:
            for line in process.stdout:
                log.write(line.replace(key, "<redacted>"))
                log.flush()
        code = process.wait()
        (output / "host-execution.json").write_text(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "image": args.image,
                    "returncode": code,
                    "route": "HTTPS local nginx; container-only hostname pin to 10.200.241.26",
                    "ci_commit": args.commit,
                    "stand_lease_id": json.loads(
                        (job / "stand-before.json").read_text()
                    )["lease_id"],
                }
            )
        )
        print(
            json.dumps(
                {"run_id": args.run_id, "returncode": code, "results": str(output)}
            )
        )
        return code


def operate(args: argparse.Namespace) -> int:
    if socket.gethostname() != "crl-llm-bench-01" or os.geteuid() != 0:
        raise RuntimeError("Requires root on the fixed benchmark VM")
    if not re.fullmatch(r"real-[0-9]+-[0-9]+", args.run_id):
        raise RuntimeError("Invalid CI run ID")
    job = ROOT / "jobs" / args.run_id
    if args.operation == "stop":
        stop(args.run_id)
        return 0
    if args.operation == "export":
        export(args.run_id, job)
        return 0
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        raise RuntimeError("Missing CI source commit")
    return execute(args, job)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "stop", "export"))
    parser.add_argument("run_id")
    parser.add_argument("--image", default="")
    parser.add_argument("--commit", default="")
    return await asyncio.to_thread(operate, parser.parse_args())


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
