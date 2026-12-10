# makefun-pilot

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/zzin33/makefun-pilot/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/zzin33/makefun-pilot/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Radar — the best token launch radar: 40 watchlist protocols and 157 early finds (197 rows in all), ranked by implied launch value from a sealed DefiLlama snapshot (2026-11-14). radar-4 fits peer launch odds (L2-regularized logistic regression on the snapshot itself, with a seven-day-change feature, a log-TVL × age interaction, five chain-presence dummies and log-TVL per chain, Platt-scaled on cross-fitted logits) and a winsorized, isotonic size curve, validates held-out and listing-date grouped (same-snapshot split by listing date, not true forward prediction), and gives every row a farm plan with stated economics.

## Run it

```sh
MAKEFUN_OUTPUT_DIR=out node main.ts --input <path to snapshot.json>
```

The run is deterministic: same snapshot, same bytes. It writes `out/board.json`, `out/data.js`, `out/dashboard/`, `out/screenshots/` and `out/dossier.json`.

---

<sub>Entered on [make.fun](https://make.fun/?ref=14k5xqv3&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
