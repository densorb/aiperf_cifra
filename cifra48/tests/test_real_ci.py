# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for real-smoke cleanup and tokenizer provenance."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
from pytest import param

ROOT = Path(__file__).resolve().parents[2]

FAKE_SSH = """#!/usr/bin/env python3
import ast,io,json,os,shlex,sys,tarfile
from pathlib import Path
host=next(arg for arg in sys.argv if arg.startswith('master@'))
assert host in ('master@10.200.241.26','master@10.200.241.69')
args=shlex.split(sys.argv[-1]); assert args[:2]==['sudo','-n']
mode=os.environ['FAKE_MODE']
metadata={'profile':'fixed-profile','topology':'4x2','fingerprint':'fixed-fingerprint','model_revision':'fixed-revision','context':262144,'replicas':[{'id':'fixed-container'}],'active':{'fingerprint':'fixed-fingerprint'},'lease_id':'fixed-lease','run_id':'real-123-456'}
def event(name):
 with open(os.environ['FAKE_LOG'],'a') as output:output.write(name+'\\n')
if args[2]=='install': event('install'); raise SystemExit(0)
if args[2]=='rm': event('delete-key'); raise SystemExit(0)
if args[2]=='tee':
 event('index-upload');json.loads(sys.stdin.read());raise SystemExit(0)
if args[2]=='tar':
 event('upload')
 with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
  files={item.name:archive.extractfile(item).read() for item in archive}
 assert files['endpoint.env'].decode()=='BENCHMARK_API_KEY='+os.environ['AIPERF_ENDPOINT_API_KEY']+'\\n'
 raise SystemExit(0)
assert args[2:4]==['python3','-']
ast.parse(sys.stdin.read())
operation=args[4];event(operation)
if operation=='--since': print(json.dumps({'kernel': {'returncode': 0}}))
elif operation=='tokenizer': sys.stdout.buffer.write(b'fake-public-tokenizer')
elif operation=='acquire': print(json.dumps(metadata))
elif operation=='release': print(json.dumps(dict(metadata,lease_released=True)))
elif operation=='run': raise SystemExit(1 if mode=='run-fail' else 0)
elif operation=='stop': raise SystemExit(1 if mode=='stop-fail' else 0)
elif operation=='index':
 assert args[args.index('--job-status')+1]==os.environ['EXPECTED_INDEX_STATUS']
 print(json.dumps({'evidence':{}}))
elif operation=='export':
 data=json.dumps({'run_status':'valid','product_status':'fail' if mode=='run-fail' else 'pass'}).encode()
 with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
  info=tarfile.TarInfo('run/evaluation.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
  telemetry=json.dumps({'status':'complete','run_id':'real-123-456','serving_fingerprint':'fixed-fingerprint'}).encode()
  info=tarfile.TarInfo('run/telemetry-coverage.json');info.size=len(telemetry);archive.addfile(info,io.BytesIO(telemetry))
else: raise AssertionError('Unexpected operation')
"""


def scenario(
    tmp_path: Path, mode: str
) -> tuple[subprocess.CompletedProcess[str], list[str], dict]:
    """Exercise the real shell wrapper with fake, never-networked SSH endpoints."""
    checkout = tmp_path / "checkout"
    shutil.copytree(ROOT / "deploy/ci", checkout / "deploy/ci")
    (checkout / "cifra48/experiments").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml",
        checkout / "cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml",
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    ssh = binaries / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o700)
    mounts = tmp_path / "ssh"
    mounts.mkdir()
    for name in ("id_ed25519", "known_hosts"):
        (mounts / name).write_text("fake")
    log = tmp_path / "calls"
    env = dict(
        os.environ,
        PATH=str(binaries) + os.pathsep + os.environ["PATH"],
        CI_PIPELINE_ID="123",
        CI_JOB_ID="456",
        CI_COMMIT_SHA="a" * 40,
        CI_DEBUG_TRACE="false",
        DEPLOY_SSH_DIR=str(mounts),
        AIPERF_RUN_IMAGE="registry.cifra48.ru/aiperf-cifra/aiperf-cifra@sha256:"
        + "b" * 64,
        AIPERF_ENDPOINT_API_KEY="fake-client-private-value",
        FAKE_LOG=str(log),
        FAKE_MODE=mode,
    )
    result = subprocess.run(
        ["bash", "deploy/ci/run-real-via-ssh.sh"],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    calls = log.read_text().splitlines()
    artifact = checkout / "artifacts/real"
    verdict = json.loads((artifact / "ci-validation.json").read_text())
    for path in artifact.rglob("*"):
        if path.is_file():
            assert env["AIPERF_ENDPOINT_API_KEY"].encode() not in path.read_bytes()
    assert env["AIPERF_ENDPOINT_API_KEY"] not in result.stdout + result.stderr
    assert "stage=execute-aiperf-and-build-results" in result.stdout
    assert "stage=validate-evidence" in result.stdout
    assert "stage=finished-exit-" in result.stdout
    return result, calls, verdict


@pytest.mark.parametrize("mode", ["success", "run-fail", "stop-fail"])
async def test_real_wrapper_cleanup_preserves_evidence_and_reservation_safety(
    tmp_path: Path, mode: str
) -> None:
    """Failed SLO retains artifacts; failed stop never releases a possibly live stand."""
    result, calls, verdict = await asyncio.to_thread(scenario, tmp_path, mode)
    assert result.returncode == (0 if mode == "success" else 1), result.stderr
    assert calls.index("stop") > calls.index("run")
    assert calls.index("--since") > calls.index("stop")
    assert "delete-key" in calls
    if mode == "stop-fail":
        assert "release" not in calls
        assert "export" not in calls
        assert verdict["run_status"] == "invalid"
    else:
        assert "export" in calls
        assert calls.index("release") > calls.index("stop")
        assert verdict["run_status"] == "valid"


def tokenizer_contract(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "benchmark_host", ROOT / "deploy/ci/benchmark-host.py"
    )
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    host.ROOT = tmp_path
    payload = tmp_path / "bad.tar"
    with tarfile.open(payload, "w") as archive:
        info = tarfile.TarInfo("../../outside")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(RuntimeError, match="Unsafe tokenizer"):
        host.install_tokenizer(payload)
    assert not (tmp_path / "tokenizers" / host.REVISION).exists()


async def test_tokenizer_archive_cannot_escape_cache(tmp_path: Path) -> None:
    """A malformed public asset bundle cannot write outside its staging directory."""
    await asyncio.to_thread(tokenizer_contract, tmp_path)


@pytest.mark.parametrize(
    ("runner_status", "indexed_status"),
    [param("running", "failed", id="interrupted-status"), param("success", "success", id="completed")],
)  # fmt: skip
async def test_case_index_survives_nonterminal_runner_status(
    tmp_path: Path, runner_status: str, indexed_status: str
) -> None:
    """A timeout must not lose the case index because runner status is still running."""

    def run() -> None:
        checkout = tmp_path / "checkout"
        shutil.copytree(ROOT / "deploy/ci", checkout / "deploy/ci")
        (checkout / "artifacts/real").mkdir(parents=True)
        binaries = tmp_path / "bin"
        binaries.mkdir()
        ssh = binaries / "ssh"
        ssh.write_text(FAKE_SSH)
        ssh.chmod(0o700)
        calls = tmp_path / "calls"
        env = dict(
            os.environ,
            PATH=str(binaries) + os.pathsep + os.environ["PATH"],
            CI_PIPELINE_ID="123",
            CI_JOB_ID="456",
            CI_JOB_STATUS=runner_status,
            CI_JOB_URL="https://gitlab.cifra48.ru/testers/aiperf_cifra/-/jobs/456",
            AIPERF_CAMPAIGN_ID="day-12",
            AIPERF_CASE_JSON='{"index":204}',
            EXPECTED_INDEX_STATUS=indexed_status,
            FAKE_LOG=str(calls),
            FAKE_MODE="success",
        )
        result = subprocess.run(
            ["bash", "deploy/ci/index-campaign-case.sh"],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert calls.read_text().splitlines() == ["index", "index-upload"]
        assert f"status={indexed_status}" in result.stdout
        assert json.loads(
            (checkout / "artifacts/real/case-summary.json").read_text()
        ) == {"evidence": {}}

    await asyncio.to_thread(run)


@pytest.mark.parametrize(
    "source",
    [
        "mirror.gcr.io/nvidia/dcgm-exporter",
        "dh-mirror.gitverse.ru/nvidia/dcgm-exporter",
        "unapproved.example/nvidia/dcgm-exporter",
    ],
)
def test_exporter_snapshot_accepts_only_pinned_approved_sources(source: str) -> None:
    spec = importlib.util.spec_from_file_location(
        "stand_session", ROOT / "deploy/ci/stand-session.py"
    )
    stand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stand)
    image = source + "@" + stand.EXPORTER_IMAGE.split("@", 1)[1]
    text = json.dumps(image) + " container-id running started-at"
    if source.startswith("unapproved"):
        with pytest.raises(RuntimeError, match="Pinned telemetry exporter"):
            stand.exporter_metadata(text)
    else:
        assert stand.exporter_metadata(text)["image"] == image
