# Architecture & Pipeline Diagrams

Visual reference for the Kalshi BTC trading monolith, rendered from Graphviz `.dot` sources.

## Monolith v2.3.0 ([`monolith/`](monolith/))
| Diagram | Description |
|---|---|
| [`01_monolith_architecture.png`](monolith/01_monolith_architecture.png) | End-to-end unified Rust TUI + Python trading engine + data collectors + residual trainer |
| [`02_residual_training_pipeline.png`](monolith/02_residual_training_pipeline.png) | Real-price market-residual pipeline (`collect-markets` → expiry split → `ResidualXGB` → fee-adjusted gate) |
| [`03_claude_failures_and_fixes.png`](monolith/03_claude_failures_and_fixes.png) | Visual map of historical Claude-session failure modes and how each was resolved in v2.0–2.1 |
| [`04_maker_vs_taker_microstructure.png`](monolith/04_maker_vs_taker_microstructure.png) | Why passive maker harvesting beats price-taking against institutional market makers |
| [`05_passive_maker_lifecycle.png`](monolith/05_passive_maker_lifecycle.png) | Full quote/cancel state machine for `post_only` bids with gamma-cutoff & adverse-move protection |
| [`06_bracket_mispricing_scanner.png`](monolith/06_bracket_mispricing_scanner.png) | Cross-bracket Dutch-book, partition sum-skew, and cumulative ladder monotonicity scanner |

## Trading Engine & Safety Gates ([`engine/`](engine/))
22 detailed diagrams covering system pipeline, Phase A safety gates, conviction regions, netting state machine, expiry exposure caps, DB schema, streak breaker, and incident anatomy. See [`engine/README.md`](engine/README.md).

## Rust Ratatui TUI ([`tui/`](tui/))
5 diagrams covering TUI module architecture, async data flow, Status tab layout, trade outcomes pipeline, and event loop. See [`tui/README.md`](tui/README.md).

## Mock Trading & Roadmap ([`mock/`](mock/))
5 diagrams covering the May 2026 mock-trading harness, gate pipeline, lessons learned, session timeline, and roadmap.

## Re-rendering `.dot` Sources
```bash
for f in diagrams/monolith/*.dot; do dot -Tpng -Gdpi=160 "$f" -o "${f%.dot}.png"; done
```
