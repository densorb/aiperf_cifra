# SPDX-License-Identifier: Apache-2.0
"""Report every planned load point, including failed, skipped and missing evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any


def summarize(plan: dict[str, Any], summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep case failures separate from measurement validity and telemetry completeness."""
    rows = []
    for case in plan["cases"]:
        attempts = sorted(
            (
                row
                for row in summaries
                if row.get("campaign_id") == plan["campaign_id"]
                and row.get("case_index") == case["index"]
            ),
            key=lambda row: int(row["run_id"].split("-")[-1]),
        )
        row: dict[str, Any] = {
            **case,
            "attempts": attempts,
            "status": "missing",
            "issues": [],
        }
        if attempts:
            latest = attempts[-1]
            evidence = latest["evidence"]
            evaluation = evidence.get("run/evaluation.json", {})
            coverage = evidence.get("run/telemetry-coverage.json", {})
            validation = evidence.get("ci-validation.json", {})
            row.update(
                run_id=latest["run_id"],
                job_url=latest["job_url"],
                artifact_url=latest["job_url"] + "/artifacts/download",
                evaluation=evaluation,
                telemetry=coverage.get("status", "missing"),
                request_error_counts=latest.get("request_error_counts", {}),
            )
            if reason := evidence.get("case.json", {}).get("skip_reason"):
                row.update(status="skipped", issues=[reason])
            else:
                row["status"] = (
                    "succeeded"
                    if latest["job_status"] == "success"
                    and validation.get("run_status") == "valid"
                    and evaluation.get("run_status") == "valid"
                    and evaluation.get("product_status") == "pass"
                    else "failed"
                )
                row["issues"] = [
                    *validation.get("issues", []),
                    *evaluation.get("issues", []),
                    *evaluation.get("slo_breaches", []),
                ]
            diagnostics = evidence.get("stand-diagnostics.json", {})
            kernel = diagnostics.get("kernel", {})
            row["kernel_evidence"] = (
                "available" if kernel.get("returncode") == 0 else "unavailable"
            )
            row["xid_events"] = [
                line
                for line in kernel.get("stdout", "").splitlines()
                if re.search(r"\bXid\b|NVRM|fallen off", line, re.I)
            ]
            row["oom_killed"] = [
                item["name"]
                for item in diagnostics.get("containers", [])
                if item.get("state", {}).get("OOMKilled")
            ]
            row["error_sources"] = {
                item["name"]: [
                    line
                    for line in item.get("logs", {}).get("stdout", "").splitlines()
                    + item.get("logs", {}).get("stderr", "").splitlines()
                    if re.search(
                        r"error|exception|timeout|out of memory|NCCL|Traceback| 50[234] ",
                        line,
                        re.I,
                    )
                ]
                for item in diagnostics.get("containers", [])
            }
        rows.append(row)
    return {
        "schema_version": "cifra48-campaign-report/v1",
        "campaign_id": plan["campaign_id"],
        "deadline": plan["deadline"],
        "scope": "Synthetic engineering load, including DAG history/fanout; no task-quality or real external tool execution assessment. Declared DAG concurrency counts sessions; fanout can exceed it. Reused prefixes exercise uncontrolled cache reuse.",
        "counts": {
            status: sum(row["status"] == status for row in rows)
            for status in ("succeeded", "failed", "skipped", "missing")
        },
        "runs": rows,
    }


def checkpoint(plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Save a compact resume cursor; raw attempts remain in the original campaign index."""
    images = set()
    fingerprints = set()
    for row in result["runs"]:
        for attempt in row.get("attempts", []):
            evidence = attempt["evidence"]
            if image := evidence.get("run/execution.json", {}).get("image_reference"):
                images.add(image)
            if fingerprint := evidence.get("stand-before.json", {}).get("fingerprint"):
                fingerprints.add(fingerprint)
    return {
        "schema_version": "cifra48-campaign-checkpoint/v1",
        "plan": plan,
        "case_statuses": {str(row["index"]): row["status"] for row in result["runs"]},
        "image_reference": next(iter(images)) if len(images) == 1 else None,
        "serving_fingerprint": next(iter(fingerprints))
        if len(fingerprints) == 1
        else None,
    }


def report(root: Path, collection_status: str) -> int:
    plan = json.loads((root / "campaign-plan.json").read_text())
    summaries = []
    collection_issues = []
    for path in (root / "cases").glob("*.json"):
        try:
            summaries.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            collection_issues.append("Incomplete case index: " + path.name)
    if collection_issues:
        collection_status = "partial"
    result = summarize(plan, summaries)
    result["collection_status"] = collection_status
    result["collection_issues"] = collection_issues
    result["campaign_status"] = (
        "passed"
        if result["counts"]["succeeded"] == len(plan["cases"])
        and collection_status == "complete"
        else "completed_with_findings"
    )
    (root / "campaign-report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# AIPerf campaign",
        "",
        result["scope"],
        "",
        f"Campaign: {result['campaign_id']}. Deadline: {result['deadline']}. Collection: {collection_status}.",
        "",
        f"Outcome: **{result['campaign_status']}**. "
        + "; ".join(f"{name}: {count}" for name, count in result["counts"].items())
        + ". Successful report generation does not mean every load point passed.",
        "",
        "| Case | Group | Profile | Concurrency | RPS target | Status | Validity / SLO | Telemetry | TTFT p95 ms | E2E p95 ms | RPS | Output tok/s | Artifacts |",
        "|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in result["runs"]:
        evaluation = row.get("evaluation", {})
        link = (
            f"[job]({row['job_url']}) / [raw]({row['artifact_url']})"
            if row.get("job_url")
            else "unavailable"
        )
        metrics = [
            evaluation.get(name)
            for name in (
                "ttft_p95_ms",
                "request_latency_p95_ms",
                "request_throughput_rps",
                "output_token_throughput_tps",
            )
        ]
        cells = " | ".join(
            f"{value:.2f}" if value is not None else "unavailable" for value in metrics
        )
        lines.append(
            f"| {row['index']} | {row['group']} | {row['profile']['name']} | {row['concurrency']} | {row['rate']} | {row['status']} | {evaluation.get('run_status', 'missing')} / {evaluation.get('product_status', 'missing')} | {row.get('telemetry', 'missing')} | {cells} | {link} |"
        )
    lines += [
        "",
        "Full diagnostics and every retry are retained in campaign-report.json and cases/. Missing observations are never replaced by zero.",
        "",
    ]
    (root / "campaign-report.md").write_text("\n".join(lines))
    if collection_status == "complete":
        (root / "campaign-checkpoint.json").write_text(
            json.dumps(checkpoint(plan, result), indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(result["counts"]))
    return int(collection_status != "complete")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--collection-status", choices=("complete", "partial"), default="complete"
    )
    args = parser.parse_args()
    raise SystemExit(await asyncio.to_thread(report, args.root, args.collection_status))


if __name__ == "__main__":
    asyncio.run(main())
