# SPDX-License-Identifier: Apache-2.0
"""Generate sequential independent GitLab jobs; no model or inference operations."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def build_cases(config: dict[str, Any], program: str) -> list[dict[str, Any]]:
    """Cover every core point first, then repeats, arrivals, recovery bursts and soak."""
    if (
        program not in {"acceptance", "day"}
        or config["schema_version"] != "cifra48-campaign/v1"
    ):
        raise ValueError("Unknown campaign program or schema")
    cases = []

    def add(
        profile: dict[str, Any],
        concurrency: int,
        *,
        repeat: int = 1,
        rate: float | None = None,
        duration: float | None = None,
        group: str = "matrix",
    ) -> None:
        if not 1 <= concurrency <= 500:
            raise ValueError("Campaign concurrency must be between 1 and 500")
        cases.append(
            {
                "index": len(cases) + 1,
                "group": group,
                "profile": profile,
                "concurrency": concurrency,
                "mode": "poisson" if rate is not None else "concurrency",
                "rate": rate,
                "repeat": repeat,
                "duration": float(config["duration"] if duration is None else duration),
                "grace": float(config["grace"]),
                "cooldown": float(config["cooldown"]),
            }
        )

    profiles = {profile["name"]: profile for profile in config["profiles"]}
    if program == "acceptance":
        for name in ("chat", "agent-linear", "agent-fork", "agent-spawn"):
            add(profiles[name], 2, duration=20.0, group="acceptance")
        return cases
    for concurrency in config["concurrency"]:
        for profile in profiles.values():
            add(profile, concurrency)
    for repeat in range(2, config["repetitions"] + 1):
        for concurrency in config["repeat_concurrency"]:
            for name in ("chat", "mixed", "agent-linear", "agent-spawn"):
                add(profiles[name], concurrency, repeat=repeat, group="repeat")
    for rate in config["rates"]:
        for name in ("chat", "mixed"):
            add(profiles[name], 500, rate=rate, group="arrival")
    for cycle in range(3):
        for concurrency in (8, 500, 8):
            add(
                profiles["mixed"],
                concurrency,
                repeat=cycle + 1,
                duration=90.0,
                group="burst-recovery",
            )
    for chunk in range(config["soak_chunks"]):
        add(
            profiles[("mixed", "agent-linear", "chat", "agent-spawn")[chunk % 4]],
            (100, 128, 256, 500)[chunk % 4],
            repeat=chunk + 1,
            duration=config["soak_duration"],
            group="soak",
        )
    return cases


def render(plan: dict[str, Any]) -> str:
    """Stages serialize jobs without success dependencies; failures remain visible."""
    selected = set(
        plan.get("selected_cases", [case["index"] for case in plan["cases"]])
    )
    cases = [case for case in plan["cases"] if case["index"] in selected]
    pipeline: dict[str, Any] = {
        "include": [{"local": "deploy/ci/campaign.gitlab-ci.yml"}],
        "workflow": {"rules": [{"when": "always"}]},
        "stages": [*[f"case-{case['index']:04d}" for case in cases], "report"],
        "variables": {
            "AIPERF_CAMPAIGN_ID": plan["campaign_id"],
            "AIPERF_CAMPAIGN_DEADLINE": plan["deadline"],
            "AIPERF_CAMPAIGN_PROGRAM": plan["program"],
            "AIPERF_CAMPAIGN_PARENT": str(plan["pipeline_id"]),
            "AIPERF_CAMPAIGN_SELECTED_CASES": json.dumps(sorted(selected)),
            "AIPERF_CAMPAIGN_RESUME_HISTORY": json.dumps(
                plan.get("resume_history", [])
            ),
        },
    }
    for case in cases:
        name = f"case-{case['index']:04d}"
        pipeline[name] = {
            "extends": ".campaign-case",
            "stage": name,
            "variables": {"AIPERF_CASE_JSON": json.dumps(case, separators=(",", ":"))},
            "when": "always",
            "allow_failure": True,
        }
    pipeline["campaign:report"] = {
        "extends": ".campaign-report",
        "stage": "report",
        "when": "always",
    }
    return json.dumps(pipeline, indent=2) + "\n"


def resume_plan(
    plan: dict[str, Any], checkpoint: dict[str, Any], image: str, fingerprint: str
) -> dict[str, Any]:
    """Continue only missing/skipped cases from the same immutable workload and runtime."""
    previous = checkpoint["plan"]
    if (
        checkpoint["schema_version"] != "cifra48-campaign-checkpoint/v1"
        or not re.fullmatch(r"day-[0-9]+", previous["campaign_id"])
        or previous["program"] != plan["program"]
        or previous["cases"] != plan["cases"]
        or not image
        or checkpoint.get("image_reference") != image
        or checkpoint.get("serving_fingerprint") != fingerprint
    ):
        raise ValueError("Resume workload, program, image or serving identity changed")
    statuses = checkpoint["case_statuses"]
    if set(statuses) != {str(case["index"]) for case in plan["cases"]} or any(
        status not in {"succeeded", "failed", "skipped", "missing"}
        for status in statuses.values()
    ):
        raise ValueError("Resume checkpoint has incomplete or unknown case statuses")
    return {
        **plan,
        "campaign_id": previous["campaign_id"],
        "selected_cases": [
            case["index"]
            for case in plan["cases"]
            if statuses[str(case["index"])] in {"skipped", "missing"}
        ],
        "resume_history": [
            *previous.get("resume_history", []),
            previous["pipeline_id"],
        ],
    }


def generate() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--program",
        choices=("acceptance", "day"),
        default=os.environ.get("AIPERF_CAMPAIGN_PROGRAM", "acceptance"),
    )
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--resume-file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("generated"))
    args = parser.parse_args()
    config = tomllib.loads(Path("cifra48/experiments/day-campaign.toml").read_text())
    pipeline_id = int(os.environ["CI_PIPELINE_ID"])
    hours = 24 if args.program == "day" else 1
    plan = {
        "schema_version": "cifra48-campaign-plan/v1",
        "campaign_id": f"day-{pipeline_id}",
        "pipeline_id": pipeline_id,
        "program": args.program,
        "created_at": datetime.now(UTC).isoformat(),
        "deadline": (datetime.now(UTC) + timedelta(hours=hours)).isoformat(),
        "cases": build_cases(config, args.program),
    }
    if args.restore:
        plan.update(
            campaign_id=os.environ["AIPERF_CAMPAIGN_ID"],
            deadline=os.environ["AIPERF_CAMPAIGN_DEADLINE"],
            pipeline_id=int(os.environ["AIPERF_CAMPAIGN_PARENT"]),
            selected_cases=json.loads(os.environ["AIPERF_CAMPAIGN_SELECTED_CASES"]),
            resume_history=json.loads(os.environ["AIPERF_CAMPAIGN_RESUME_HISTORY"]),
        )
    elif args.resume_file:
        base = tomllib.loads(
            Path(
                "cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml"
            ).read_text()
        )
        plan = resume_plan(
            plan,
            json.loads(args.resume_file.read_text()),
            os.environ.get("AIPERF_RUN_IMAGE", ""),
            base["resources"]["configuration_revision"],
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "campaign-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (args.output / "campaign-child.yml").write_text(render(plan))
    print(
        f"{plan['campaign_id']}: {len(plan.get('selected_cases', plan['cases']))} scheduled / "
        f"{len(plan['cases'])} total cases; deadline {plan['deadline']}"
    )


async def main() -> None:
    await asyncio.to_thread(generate)


if __name__ == "__main__":
    asyncio.run(main())
