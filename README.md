# 0/1 Knapsack Blitz: Fastest Solver Wins

Exact 0/1 knapsack solver in Python 3.13, standard library only.

Bounty: https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313

[![bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/freysiatiara/knapsack-blitz-20261208/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/freysiatiara/knapsack-blitz-20261208/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

## How it works

`main.py` reads a batch of knapsack cases from `/input/<id>.in`
(`MAKEFUN_INPUT_DIR`, default `/input`) and writes one optimal value
per case to `/output/<id>.out` (`MAKEFUN_OUTPUT_DIR`, default
`/output`). Local use: `python3 main.py <input.in> <output.out>`.

Per case it picks the cheapest exact method that applies:

- all usable items fit in the capacity → sum of their values;
- capacity DP when `n × W` is small — slice/`map` vectorised update,
  pure Python but C-speed inner loops;
- value DP (min weight per value) when `n × total value` is small;
- meet-in-the-middle for `n ≤ 32`, with Pareto-pruned subset lists
  combined by binary search;
- Pareto-frontier list method as a fallback.

Items heavier than the capacity or worth 0 are dropped first. One
deliberate non-optimisation: item-level "dominance" pruning is **not**
used — it is unsound for 0/1 knapsack (e.g. items `(1,100)`,
`(2,100)`, `(2,1)` with `W=3`: the unique optimum `200` contains the
"dominated" `(2,100)` item; dropping it gives `101`). Only Pareto
*states* are pruned, which is safe.

## License

MIT — see [LICENSE](LICENSE).
