# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless HTTP scrape evidence emitted by the existing metrics collectors."""

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import aiofiles
import orjson


class RawMetricsWriter:
    """Keep one append-only stream per endpoint, including unchanged responses."""

    def __init__(self, directory: Path, endpoint: str) -> None:
        self.directory = directory
        self.endpoint = endpoint
        self.path = directory / (
            hashlib.sha256(endpoint.encode()).hexdigest() + ".jsonl"
        )
        self._lock = asyncio.Lock()

    async def write(self, **event: Any) -> None:
        """Serialize concurrent boundary and periodic scrapes without interleaving."""
        async with self._lock:
            await asyncio.to_thread(self.directory.mkdir, parents=True, exist_ok=True)
            async with aiofiles.open(self.path, "ab") as output:
                await output.write(
                    orjson.dumps({"endpoint_url": self.endpoint, **event}) + b"\n"
                )
