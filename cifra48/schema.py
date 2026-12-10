# SPDX-License-Identifier: Apache-2.0
"""Strict experiment input for the single-turn pilot, separate from AIPerf YAML."""

from __future__ import annotations

from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, model_validator

from aiperf.common.models.base_models import AIPerfBaseModel


class PilotModel(AIPerfBaseModel):
    """Declared context limits and a tokenizer available without hub access."""

    model_config = ConfigDict(extra="forbid", strict=True)
    served_name: str = Field(
        min_length=1, description="Model name sent to the endpoint."
    )
    revision: str = Field(
        min_length=1, description="Pinned model revision or mock identity."
    )
    tokenizer: str = Field(
        description="Local tokenizer directory, or builtin for mock only."
    )
    model_context: int = Field(
        gt=0, description="Declared model context limit in tokens."
    )
    engine_context: int = Field(
        gt=0, description="Configured engine context limit in tokens."
    )
    route_context: int = Field(
        gt=0, description="Configured route context limit in tokens."
    )
    guard_tokens: int = Field(
        default=32, ge=0, description="Additional context safety reserve."
    )


class PilotRoute(AIPerfBaseModel):
    """One client entry point with explicit routing ownership."""

    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["mock", "direct", "provider-dev", "litellm-router"] = Field(
        description="mock; Nginx; provider then Nginx; or LiteLLM directly to backends."
    )
    url: str = Field(
        description="Root HTTP URL without credentials, query or API path."
    )
    path: str = Field(
        default="/v1/chat/completions",
        pattern=r"^/[^?#\s]*$",
        description="Chat completion API path appended to the root URL.",
    )
    api_key_env: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Environment variable holding the Bearer token; never its value.",
    )

    @model_validator(mode="after")
    def validate_root_url(self) -> Self:
        """Reject embedded credentials and ambiguous API path concatenation."""
        url = urlsplit(self.url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
        ):
            raise ValueError("route.url must be a credential-free root HTTP(S) URL")
        if self.kind == "mock" and url.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("mock route must use a loopback hostname")
        return self


class PilotLoad(AIPerfBaseModel):
    """Exactly one bounded profiling phase; all limits have explicit meaning."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    mode: Literal["concurrency", "constant", "poisson"] = Field(
        description="Arrival mode."
    )
    concurrency: int = Field(
        gt=0,
        le=500,
        description="Maximum concurrency; DAG fanout can exceed session slots.",
    )
    requests: int = Field(
        gt=0, le=100000, description="Upper bound on profiling requests."
    )
    rate: float | None = Field(
        default=None, gt=0, description="Target RPS for rate modes."
    )
    duration: float | None = Field(
        default=None, gt=0, description="Optional sending duration."
    )
    warmup_requests: int = Field(
        default=0, ge=0, description="Excluded warmup request budget."
    )
    output_tokens: int = Field(gt=0, description="Reserved output tokens per request.")
    timeout: float = Field(
        default=30.0, gt=0, description="Per-request timeout in seconds."
    )
    grace: float | None = Field(
        default=None,
        ge=0,
        description="Duration-run drain window; unset uses 30 seconds.",
    )
    output_policy: Literal["natural", "ignore-eos"] = Field(
        default="natural",
        description="Natural completion up to the cap, or engine-specific ignore_eos.",
    )

    @model_validator(mode="after")
    def validate_arrival_mode(self) -> Self:
        """A requested RPS must reach AIPerf or be rejected."""
        if (self.mode == "concurrency") != (self.rate is None):
            raise ValueError("rate is required only for constant/poisson arrival modes")
        if self.requests < self.concurrency:
            raise ValueError("requests must cover at least one full concurrency wave")
        if self.duration is None and self.grace is not None:
            raise ValueError("explicit grace requires a duration-based profiling phase")
        return self


class PilotSLO(AIPerfBaseModel):
    """Small pilot verdict; missing observations never become passing zeros."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    min_records: int = Field(gt=0, description="Required observed profiling requests.")
    success_fraction: float = Field(
        ge=0, le=1, description="Minimum successful fraction."
    )
    ttft_p95_ms: float = Field(gt=0, description="Maximum successful-request p95 TTFT.")
    latency_p95_ms: float = Field(
        gt=0, description="Maximum successful-request p95 latency."
    )


class PilotRuntime(AIPerfBaseModel):
    """Generator resources and an independent wall clock limit including startup."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    workers: int = Field(default=1, gt=0, le=64, description="AIPerf workers.")
    record_processors: int = Field(
        default=1, gt=0, le=64, description="AIPerf record processors."
    )
    wall_timeout: float = Field(
        default=900.0, gt=0, description="Maximum AIPerf process lifetime in seconds."
    )


class PilotResources(AIPerfBaseModel):
    """Operator declarations for later resource comparisons, not runtime discovery."""

    model_config = ConfigDict(extra="forbid", strict=True)
    engine: str = Field(min_length=1, description="Inference engine name.")
    engine_revision: str = Field(min_length=1, description="Pinned engine version.")
    configuration_revision: str = Field(
        min_length=1, description="Stand configuration commit or immutable identity."
    )
    gpu_model: str = Field(min_length=1, description="GPU model in the reserved pool.")
    gpu_count: int = Field(gt=0, description="Total GPUs reserved for this experiment.")
    replicas: int = Field(gt=0, description="Serving replica count.")
    tensor_parallel: int = Field(
        gt=0, description="Tensor parallel degree per replica."
    )
    gpu_pool: str = Field(min_length=1, description="Reserved stand pool identity.")


class PilotTelemetry(AIPerfBaseModel):
    """Explicit metrics paths independent of the inference load-balancing path."""

    model_config = ConfigDict(extra="forbid", strict=True)
    dcgm_url: str = Field(description="Credential-free remote DCGM /metrics URL.")
    server_urls: list[str] = Field(
        min_length=1, description="Distinct per-replica /metrics URLs."
    )
    max_gap_seconds: float = Field(
        default=3.0,
        gt=0,
        allow_inf_nan=False,
        description="Largest allowed collection gap within either phase, including phase edges.",
    )

    @model_validator(mode="after")
    def validate_urls(self) -> Self:
        """Keep metrics credentials and interpolation out of persisted experiments."""
        urls = [self.dcgm_url, *self.server_urls]
        for value in urls:
            url = urlsplit(value)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or url.path != "/metrics"
                or any(marker in value for marker in ("${", "{{", "{%"))
            ):
                raise ValueError(
                    "telemetry URLs must be credential-free HTTP(S) /metrics URLs"
                )
        if len(set(urls)) != len(urls):
            raise ValueError("telemetry endpoints must be distinct")
        return self


class ConversationWorkload(AIPerfBaseModel):
    """Native DAG conversation topology; real responses feed subsequent turns."""

    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["linear", "fork", "spawn"] = Field(description="Native DAG topology.")
    turns: int = Field(
        default=4, ge=2, le=12, description="Sequential turns per branch."
    )
    fanout: int = Field(
        default=2, ge=1, le=4, description="Children per branching root."
    )
    think_time_ms: int = Field(
        default=100, ge=0, le=60000, description="Delay before a follow-up turn."
    )


class PilotExperiment(AIPerfBaseModel):
    """Chat workload contract shared by offline planning and endpoint execution."""

    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["cifra48-pilot/v1"] = Field(
        description="Pilot contract version."
    )
    name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$", description="Experiment label."
    )
    seed: int = Field(
        default=42, ge=0, description="Deterministic dataset/schedule seed."
    )
    prompts: list[str] = Field(
        min_length=1, description="Single-user-turn prompt corpus."
    )
    prompt_output_tokens: list[int] | None = Field(
        default=None,
        description="Optional output caps aligned with prompts, for mixed workloads.",
    )
    conversation: ConversationWorkload | None = Field(
        default=None, description="Optional multi-turn or branching workload."
    )
    model: PilotModel = Field(description="Pinned model and context declarations.")
    route: PilotRoute = Field(description="Entry point under test.")
    load: PilotLoad = Field(description="Bounded load phase and drain policy.")
    slo: PilotSLO = Field(description="Per-run pilot acceptance criteria.")
    runtime: PilotRuntime = Field(
        default_factory=PilotRuntime, description="Load generator limits."
    )
    resources: PilotResources | None = Field(
        default=None, description="Declared serving resources; unverified until P2."
    )
    telemetry: PilotTelemetry | None = Field(
        default=None,
        description="Opt-in native DCGM and per-backend collectors with raw evidence and coverage checks.",
    )

    @property
    def output_lengths(self) -> list[int]:
        """Return each prompt's cap, including the uniform-load fallback."""
        return self.prompt_output_tokens or [self.load.output_tokens] * len(
            self.prompts
        )

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        """Keep mock token counting out of real-model plans."""
        if any(not prompt.strip() for prompt in self.prompts):
            raise ValueError("prompts must contain non-empty user text")
        if any(
            "${" in prompt or "{{" in prompt or "{%" in prompt
            for prompt in self.prompts
        ):
            raise ValueError(
                "pilot prompts cannot contain AIPerf interpolation directives"
            )
        if self.route.kind != "mock" and self.model.tokenizer == "builtin":
            raise ValueError(
                "real model plans require a local tokenizer with chat template"
            )
        if self.slo.min_records > self.load.requests:
            raise ValueError("slo.min_records exceeds the profiling request budget")
        if self.prompt_output_tokens is not None and (
            len(self.prompt_output_tokens) != len(self.prompts)
            or any(
                cap <= 0 or cap > self.load.output_tokens
                for cap in self.prompt_output_tokens
            )
        ):
            raise ValueError(
                "prompt_output_tokens must align with prompts and fit output_tokens"
            )
        for value in (
            self.model.served_name,
            self.model.tokenizer,
            self.route.url,
            self.route.path,
        ):
            if any(marker in value for marker in ("${", "{{", "{%")):
                raise ValueError(
                    "endpoint and tokenizer fields cannot contain interpolation"
                )
        return self
