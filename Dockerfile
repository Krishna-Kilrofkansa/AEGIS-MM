FROM ghcr.io/astral-sh/uv:0.5.11-python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    NUMBA_CACHE_DIR=/app/.numba_cache

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src ./src
COPY Makefile ./Makefile
COPY docs ./docs

RUN uv sync --frozen --no-dev && \
    uv run --no-sync python -m src.warmup

CMD ["uv", "run", "--no-sync", "python", "-m", "src.cli", "--seed", "42"]
