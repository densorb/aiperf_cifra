# SPDX-License-Identifier: Apache-2.0
"""Plan and execute Cifra48 single-turn benchmarks and engineering load series."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import orjson
from pydantic import ValidationError

from cifra48.campaign import campaign_case
from cifra48.evaluation import evaluate_directory
from cifra48.execution import run_endpoint, run_mock
from cifra48.planning import prepare_plan
from cifra48.schema import PilotExperiment
from cifra48.suites import plan_suite, run_suite, suite_report


async def dispatch(args: argparse.Namespace) -> int:
    """Execute one explicit operation and leave all evidence in its run directory."""
    if args.command == "schema":
        print(
            orjson.dumps(
                PilotExperiment.model_json_schema(), option=orjson.OPT_INDENT_2
            ).decode()
        )
        return 0
    if args.command == "plan":
        await prepare_plan(args.experiment, args.output)
        print(f"Plan saved to {args.output}; no inference requests sent")
        return 0
    if args.command == "campaign-case":
        return await campaign_case(args.experiment, args.case, args.output)
    if args.command == "run":
        return await run_endpoint(args.experiment, args.output)
    if args.command == "suite-plan":
        await plan_suite(args.experiment, args.suite, args.output)
        print(f"Series saved to {args.output}; no inference requests sent")
        return 0
    if args.command == "suite-run":
        return await run_suite(args.output)
    if args.command == "suite-report":
        await suite_report(args.output.resolve())
        print(f"Series report saved to {args.output}")
        return 0
    if args.command == "mock":
        if not 0 <= args.error_rate <= 100:
            raise ValueError("Mock error rate must be between 0 and 100 percent")
        return await run_mock(args.experiment, args.output, error_rate=args.error_rate)
    verdict = await evaluate_directory(args.output)
    print(orjson.dumps(verdict, option=orjson.OPT_INDENT_2).decode())
    return 0 if verdict["product_status"] == "pass" else 1


def main() -> int:
    """Parse arguments; configuration errors exit 2 without echoing input payloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print the experiment JSON Schema")
    for command in ("plan", "mock", "run", "suite-plan", "campaign-case"):
        action = sub.add_parser(command)
        action.add_argument("--experiment", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
        if command == "campaign-case":
            action.add_argument("--case", type=Path, required=True)
        if command == "mock":
            action.add_argument("--error-rate", type=float, default=0)
        if command == "suite-plan":
            action.add_argument("--suite", type=Path, required=True)
    for command in ("suite-run", "suite-report"):
        sub.add_parser(command).add_argument("--output", type=Path, required=True)
    sub.add_parser("evaluate").add_argument("--output", type=Path, required=True)
    try:
        return asyncio.run(dispatch(parser.parse_args()))
    except ValidationError as error:
        locations = [
            ".".join(map(str, item["loc"]))
            for item in error.errors(include_input=False)
        ]
        print("Invalid experiment fields: " + ", ".join(locations), file=sys.stderr)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Pilot error: {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
