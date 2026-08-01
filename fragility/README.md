# `fragility` — NDX / AI-infra fragility-state estimator

Continuous state in [0,1], decomposed by layer. Never a binary top-call.

> **This build emits no fragility number.** No point-in-time market data was
> reachable in the environment it was written in, so the coverage gate suppresses
> the point estimate and returns the interval `[0, 1]`. See
> [`../docs/METHODOLOGY.md`](../docs/METHODOLOGY.md) for what is and is not
> delivered, and the wire-up order.

## Quickstart

```bash
python -m fragility status      # what is wired, what is missing, by feed
python -m fragility selftest    # end-to-end run on synthetic data
python -m fragility episodes    # episodes to score; analog training set
python -m fragility ladder --help

python -m unittest discover -s fragility/tests -t .   # 58 tests
python -m fragility.gen_docs                          # regenerate reference docs
```

## Layout

| Module | Contents |
|---|---|
| `contracts.py` | PIT data contract; vintage filtering; no-fabrication gate |
| `normalize.py` | Expanding-window normalisers; level *and* rate-of-change |
| `registry.py` | Signal definitions; falsifier and lead-time enforcement |
| `signals/` | `ndx` · `physical` · `memory` · `financing` · `novel` (CFI, BRD) |
| `sleeve.py` | Cap-weighted AI-infra sleeve, AI-revenue haircut, node floors |
| `book.py` | Book valuation, option elasticity, beta cascade |
| `bs.py` | Black-Scholes with greeks and elasticity |
| `ladder.py` | Action ladder costed in bps/yr and book dollars |
| `aggregate.py` | Layer combination, concordance term, coverage gate |
| `backtest/` | Episode derivation, purged k-fold + embargo, DSR, White's RC |
| `sources.py` | Source and PIT-risk attribution for all 66 series |

## Invariants the tests enforce

- Revisions never rewrite history (`asof` filters on publication, not reference).
- A signal cannot register without a falsifier or with a zero lead time.
- Missing data yields `None`, never a neutral 0.5.
- Purged k-fold removes overlapping labels; embargo removes trailing leakage;
  walk-forward never trains on the future.
- Deflated Sharpe penalises trial count; pure noise does not clear it.
- Every registered series has a documented source and PIT-risk grade.
