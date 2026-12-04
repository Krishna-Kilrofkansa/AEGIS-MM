.PHONY: test bench run

SEED ?= 42
INPUT_FEED ?=

test:
	uv run pytest -q

bench:
	uv run python -m src.cli --bench --seed $(SEED)

run:
ifdef INPUT_FEED
	uv run python -m src.cli --seed $(SEED) --input-feed $(INPUT_FEED)
else
	uv run python -m src.cli --seed $(SEED)
endif
