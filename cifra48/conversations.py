# SPDX-License-Identifier: Apache-2.0
"""Build native DAG records and preflight every cumulative conversation context."""

from __future__ import annotations

from typing import Any

from cifra48.schema import PilotExperiment


def conversation_records(experiment: PilotExperiment) -> list[dict[str, Any]]:
    """Keep root corpora distinct; forks inherit history, spawns start fresh and join."""
    spec = experiment.conversation
    if spec is None:
        raise ValueError("Conversation definition is required")
    records = []
    for index, prompt in enumerate(experiment.prompts):
        root = f"session-{index}"
        cap = experiment.output_lengths[index]

        def turns(count: int, first: str, cap: int) -> list[dict[str, Any]]:
            return [
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": first
                            if turn == 0
                            else "Continue the analysis using the preceding result. Return a detailed next step.",
                        }
                    ],
                    "max_tokens": cap,
                    "delay": 0 if turn == 0 else spec.think_time_ms,
                    **(
                        {"extra": {"ignore_eos": True}}
                        if experiment.load.output_policy == "ignore-eos"
                        else {}
                    ),
                }
                for turn in range(count)
            ]

        parent = turns(
            spec.turns if spec.mode == "linear" else (1 if spec.mode == "fork" else 2),
            prompt,
            cap,
        )
        if spec.mode != "linear":
            children = [f"{root}-child-{child}" for child in range(spec.fanout)]
            parent[0]["forks" if spec.mode == "fork" else "spawns"] = children
            for child in children:
                records.append(
                    {
                        "session_id": child,
                        "turns": turns(
                            spec.turns,
                            prompt
                            if spec.mode == "spawn"
                            else "Review the preceding answer and develop an independent solution.",
                            cap,
                        ),
                    }
                )
        records.append({"session_id": root, "turns": parent})
    from aiperf.dataset.loader.dag_jsonl_models import DagConversation

    for record in records:
        DagConversation.model_validate(record)
    return records


def conversation_budget(
    experiment: PilotExperiment, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Count rendered prefixes plus worst-case prior output caps before any request."""
    if experiment.model.tokenizer == "builtin":
        from aiperf.common.tokenizer import Tokenizer

        tokenizer = Tokenizer.from_pretrained("builtin")

        def count(messages: list[dict[str, str]]) -> int:
            return sum(len(tokenizer.encode(item["content"])) + 16 for item in messages)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            experiment.model.tokenizer, local_files_only=True, trust_remote_code=False
        )

        def count(messages: list[dict[str, str]]) -> int:
            return len(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )

    by_id = {item["session_id"]: item for item in records}
    children = {
        child
        for item in records
        for turn in item["turns"]
        for key in ("forks", "spawns")
        for child in turn.get(key, [])
    }
    limit = min(
        experiment.model.model_context,
        experiment.model.engine_context,
        experiment.model.route_context,
    )
    budgets = []

    def visit(session: str, history: list[dict[str, str]], prior_caps: int) -> None:
        for index, turn in enumerate(by_id[session]["turns"]):
            history = [*history, *turn["messages"]]
            needed = (
                count(history)
                + prior_caps
                + turn["max_tokens"]
                + experiment.model.guard_tokens
            )
            if needed > limit:
                raise ValueError(
                    f"Context overflow: session {session} turn {index} reserves {needed}; limit {limit}"
                )
            budgets.append(
                {"session_id": session, "turn": index, "reserved_tokens": needed}
            )
            history = [*history, {"role": "assistant", "content": ""}]
            # Reserve template boundaries in addition to each previous generated output.
            prior_caps += turn["max_tokens"] + 16
            for child in turn.get("forks", []):
                visit(child, history, prior_caps)
            for child in turn.get("spawns", []):
                visit(child, [], 0)

    for root in by_id.keys() - children:
        visit(root, [], 0)
    return {
        "counting": "chat-template plus worst-case previous output caps and boundary reserve",
        "turns": budgets,
        "max_reserved_tokens": max(item["reserved_tokens"] for item in budgets),
        "effective_context_tokens": limit,
    }
