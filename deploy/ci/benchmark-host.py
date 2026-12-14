# SPDX-License-Identifier: Apache-2.0
"""Fixed benchmark-VM operations, bounded by a host lock and pinned image."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import grp
import gzip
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
import threading
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

ROOT = Path("/opt/aiperf-cifra")
REVISION = "236dfdf285828023ca3bcd3f37366c58a3469b13"
CONTAINER_PREFIX = "aiperf-"


def progress(message: str) -> None:
    """Keep stdout machine-readable for JSON and tar streams."""
    print(
        f"[{datetime.now(UTC).isoformat(timespec='seconds')}] benchmark-host {message}",
        file=sys.stderr,
        flush=True,
    )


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


def contains_secret(path: Path, key: bytes) -> bool:
    """Scan large raw exports in bounded memory, including compressed streams."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as source:
        tail = b""
        while chunk := source.read(1024 * 1024):
            block = tail + chunk
            if key in block:
                return True
            tail = block[-max(len(key) - 1, 1) :]
    return False


def compress_evidence(output: Path) -> None:
    """Retain every byte of large time series while reducing artifact disk usage."""
    for path in output.rglob("*.jsonl"):
        progress(f"compressing {path.relative_to(output)} bytes={path.stat().st_size}")
        target = path.with_suffix(path.suffix + ".gz")
        temporary = target.with_suffix(".pending")
        with (
            path.open("rb") as source,
            gzip.open(temporary, "wb", compresslevel=3) as destination,
        ):
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        temporary.rename(target)
        path.unlink()
        progress(
            f"compressed {target.relative_to(output)} bytes={target.stat().st_size}"
        )


def case_index(args: argparse.Namespace) -> None:
    """Save compact evidence separately so a failed artifact upload cannot erase a case."""
    if (
        not re.fullmatch(r"day-[0-9]+", args.campaign)
        or not 1 <= args.case_index <= 1000
    ):
        raise RuntimeError("Invalid campaign identity")
    output = ROOT / "results" / args.run_id
    directory = ROOT / "campaigns" / args.campaign
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "campaign_id": args.campaign,
        "case_index": args.case_index,
        "run_id": args.run_id,
        "job_status": args.job_status,
        "job_url": args.job_url,
        "evidence": {},
    }
    for relative in (
        "host-execution.json",
        "ci-validation.json",
        "stand-before.json",
        "stand-after.json",
        "run/campaign-case.json",
        "run/evaluation.json",
        "run/execution.json",
        "run/telemetry-coverage.json",
        "run/telemetry-summary.json",
    ):
        path = output / relative
        if path.is_file():
            try:
                summary["evidence"][relative] = json.loads(path.read_text())
            except (OSError, ValueError):
                summary["evidence"][relative] = {
                    "error": "evidence unreadable or incomplete"
                }
    records = output / "run/aiperf/profile_export.jsonl.gz"
    counts: dict[str, int] = {}
    if records.is_file():
        with gzip.open(records, "rb") as source:
            for line in source:
                try:
                    record = json.loads(line)
                except ValueError:
                    counts["malformed-record"] = counts.get("malformed-record", 0) + 1
                    continue
                if record.get("metadata", {}).get("benchmark_phase") != "profiling":
                    continue
                error = record.get("error")
                if error:
                    signature = json.dumps(
                        {
                            key: error.get(key)
                            for key in ("code", "type", "cause_chain")
                        },
                        sort_keys=True,
                    )
                    counts[signature] = counts.get(signature, 0) + 1
                elif record.get("metadata", {}).get("was_cancelled"):
                    counts["cancelled"] = counts.get("cancelled", 0) + 1
    summary["request_error_counts"] = counts
    (directory / (args.run_id + ".json")).write_text(
        json.dumps(summary, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, allow_nan=False))


def export(run_id: str, job: Path) -> None:
    progress(f"export-start run_id={run_id}")
    output = ROOT / "results" / run_id
    key = api_key(job).encode()
    if not output.is_dir():
        raise RuntimeError("No benchmark evidence directory exists")
    if any(path.is_symlink() for path in output.rglob("*")):
        raise RuntimeError("Unsafe symlink in evidence; nothing exported")
    compress_evidence(output)
    for path in output.rglob("*"):
        if path.is_file():
            progress(f"checking-private-data {path.relative_to(output)}")
        if path.is_symlink() or path.is_file() and contains_secret(path, key):
            raise RuntimeError("Unsafe evidence blocked; nothing exported")
    progress(f"streaming-artifact-archive run_id={run_id}")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        archive.add(output, arcname=".")
    progress(f"export-complete run_id={run_id}")


def sample_generator(name: str, output: Path, finished: threading.Event) -> None:
    """Record client CPU, RSS, PIDs and network counters independently of request results."""
    next_progress = monotonic()
    with (output / "generator-stats.jsonl").open("w") as destination:
        while not finished.is_set():
            result = docker("stats", "--no-stream", "--format", "{{json .}}", name)
            row = {
                "timestamp": datetime.now(UTC).isoformat(),
                "returncode": result.returncode,
                "sample": None,
            }
            if result.returncode == 0 and result.stdout.strip():
                row["sample"] = json.loads(result.stdout)
            destination.write(json.dumps(row) + "\n")
            destination.flush()
            if monotonic() >= next_progress:
                sample = row["sample"] or {}
                progress(
                    f"container={name} CPU={sample.get('CPUPerc', 'unavailable')} "
                    f"memory={sample.get('MemUsage', 'unavailable')} "
                    f"PIDs={sample.get('PIDs', 'unavailable')}"
                )
                next_progress = monotonic() + 60
            finished.wait(5)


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
        case_file = job / "case.json"
        if case_file.is_file():
            case_file.chmod(0o644)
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
            *(
                ["--volume", str(case_file) + ":/case.json:ro"]
                if case_file.is_file()
                else []
            ),
            args.image,
            "campaign-case" if case_file.is_file() else "run",
            *(["--case", "/case.json"] if case_file.is_file() else []),
            "--experiment",
            "/experiment.toml",
            "--output",
            "/results/run",
        ]
        progress(f"starting-generator run_id={args.run_id}")
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        finished = threading.Event()
        monitor = threading.Thread(
            target=sample_generator,
            args=(CONTAINER_PREFIX + args.run_id, output, finished),
            daemon=True,
        )
        monitor.start()
        with (output / "host-run.log").open("w") as log:
            for line in process.stdout:
                log.write(line.replace(key, "<redacted>"))
                log.flush()
        code = process.wait()
        progress(f"generator-finished run_id={args.run_id} exit={code}")
        finished.set()
        monitor.join(timeout=35)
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
    if args.operation == "index":
        case_index(args)
        return 0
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
    parser.add_argument("operation", choices=("run", "stop", "export", "index"))
    parser.add_argument("run_id")
    parser.add_argument("--campaign", default="")
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument(
        "--job-status", choices=("success", "failed", "canceled"), default="failed"
    )
    parser.add_argument("--job-url", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--commit", default="")
    return await asyncio.to_thread(operate, parser.parse_args())


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
