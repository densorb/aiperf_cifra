# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DCGM unsupported sentinels are not valid temperature or power samples."""

import pytest

from aiperf.gpu_telemetry.dcgm_collector import DCGMTelemetryCollector


@pytest.mark.parametrize(
    "value", ["NaN", "+Inf", "9.223372036854776e18", "140737488355330"]
)
def test_dcgm_unavailable_temperature_preserves_other_metrics(value: str) -> None:
    collector = DCGMTelemetryCollector("http://exporter/metrics")
    text = f'DCGM_FI_DEV_GPU_TEMP{{gpu="0",UUID="GPU-0",modelName="H200"}} {value}\nDCGM_FI_DEV_POWER_USAGE{{gpu="0",UUID="GPU-0",modelName="H200"}} 0\n'
    record = collector._parse_metrics_to_records(text)[0]
    assert record.telemetry_data.nvidia_temperature is None
    assert record.telemetry_data.nvidia_power_usage == 0
