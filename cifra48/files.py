# SPDX-License-Identifier: Apache-2.0
"""Async file boundary and canonical hashes for experiment evidence."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import aiofiles
import orjson

from aiperf.common.path_safety import safe_read_template_path


async def read_text(path: Path) -> str:
    """Read a regular non-symlink file, rejecting missing or unsafe inputs."""
    content = await asyncio.to_thread(safe_read_template_path, str(path))
    if content is None:
        raise ValueError(f"Cannot read regular non-symlink input file: {path}")
    return content


async def write_json(path: Path, value: Any) -> None:
    """Persist JSON with deterministic formatting and an ending newline."""
    async with aiofiles.open(path, "wb") as output:
        await output.write(orjson.dumps(value, option=orjson.OPT_INDENT_2) + b"\n")


def content_hash(value: Any) -> str:
    """Hash the canonical JSON representation, independent of key order."""
    encoded = orjson.dumps(value, option=orjson.OPT_SORT_KEYS)
    return "sha256:" + hashlib.sha256(encoded).hexdigest()
