# SPDX-License-Identifier: Apache-2.0
FROM ghcr.io/astral-sh/uv@sha256:1ffe3dc06d4a9a2116279620f21dd1fdb7e3c2b2ca80095010bde524c61dfabd AS uv
FROM python:3.13-slim-bookworm@sha256:386df64585134ba00b1d5e307acb1e72f33e9e87dbbb00aad9b8f24dbb51db72 AS runtime
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    HOME=/tmp
COPY pyproject.toml uv.lock README.md LICENSE ATTRIBUTIONS.md ./
COPY src ./src
RUN --mount=type=cache,target=/tmp/.cache/uv uv sync --locked --no-default-groups \
    && mkdir -p /opt/tiktoken-cache \
    && python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"
COPY tests/aiperf_mock_server ./tests/aiperf_mock_server
COPY cifra48 ./cifra48
RUN useradd --uid 10001 --no-create-home benchmark
USER 10001:10001
ENTRYPOINT ["python", "-m", "cifra48"]
CMD ["--help"]

FROM runtime AS check
USER root
COPY deploy/ci ./deploy/ci
RUN --mount=type=cache,target=/tmp/.cache/uv uv sync --locked --no-default-groups --extra dev
RUN bash cifra48/check.sh /tmp/cifra48-check

FROM scratch AS check-artifacts
COPY --from=check /tmp/cifra48-check /results
