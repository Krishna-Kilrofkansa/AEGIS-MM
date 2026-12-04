"""CLI entrypoint for deterministic multi-regime evaluation and out-of-sample replay."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.arena import ArenaConfig, SimulationArena, StrategyMetrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for simulation, replay, and benchmarking."""
    parser = argparse.ArgumentParser(
        prog="yubi-adversarial-mm",
        description="Yubi Challenge Problem 3: Adversarial Market-Making Agent",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Explicit RNG seed for deterministic execution (default: 42).",
    )
    parser.add_argument(
        "--regime",
        choices=["all", "noise", "momentum", "toxic", "adversarial"],
        default="all",
        help="Market regime to simulate (default: all).",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=2000,
        help="Number of synthetic events to simulate (default: 2000).",
    )
    parser.add_argument(
        "--input-feed",
        type=Path,
        default=None,
        help="Optional path to an out-of-sample CSV/JSONL market data feed.",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run extended 10,000-event benchmark.",
    )
    return parser.parse_args(argv)


def format_comparison_table(results: list[StrategyMetrics]) -> str:
    """Format a crisp comparison table across baselines and AdaptiveGLFT."""
    header = (
        f"{'Strategy':<16} {'PnL':>8} {'Sharpe':>8} {'MaxDD':>8} {'InvVar':>8} "
        f"{'Mk5':>7} {'Mk20':>7} {'Viol':>5} {'p50(us)':>8} {'p99(us)':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in results:
        lines.append(
            f"{m.strategy_name:<16} {m.terminal_pnl_ticks:>8d} {m.sharpe:>8.3f} "
            f"{m.max_drawdown_ticks:>8d} {m.inventory_variance:>8.2f} "
            f"{m.markout_5_ticks:>7.2f} {m.markout_20_ticks:>7.2f} "
            f"{m.invariant_violations:>5d} {m.p50_latency_us:>8.2f} {m.p99_latency_us:>8.2f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run multi-regime evaluation and print the strategy comparison table."""
    args = parse_args(argv)
    num_steps = 10_000 if args.bench else args.events
    config = ArenaConfig(
        seed=args.seed,
        num_steps=num_steps,
        regime=args.regime,
        input_feed=args.input_feed,
    )
    results = SimulationArena(config).evaluate_all()
    print(format_comparison_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
