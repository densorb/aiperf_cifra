# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An explicit backend list must not include a load-balanced inference scrape."""

from aiperf.config.flags.cli_config import CLIConfig
from aiperf.server_metrics.manager import ServerMetricsManager
from tests.unit.conftest import make_run_from_cli


def test_explicit_backend_urls_exclude_balancer_and_deduplicate() -> None:
    run = make_run_from_cli(
        CLIConfig(
            model_names=["test"],
            urls=["https://balancer.example"],
            server_metrics=["http://backend:8001", "http://backend:8001/metrics"],
        )
    )
    run.cfg.server_metrics.include_inference_endpoints = False
    manager = ServerMetricsManager(run=run)
    assert manager._server_metrics_endpoints == ["http://backend:8001/metrics"]
