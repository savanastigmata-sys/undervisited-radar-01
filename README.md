# undervisited-radar-01

[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/savanastigmata-sys/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/savanastigmata-sys/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for **Undervisited Radar: Rank the Next Roblox Breakout** ($500, make.fun).
Reads one snapshot of game records from `/input/<id>.in`, writes a ranked shortlist
of at most 10 game ids (under 25,000 visits) most likely to pass 100,000 visits
within the next 30 days to `/output/<id>.out`.

## Method

Per-game logistic regression on 20 features: log-linear growth slope and R² of the
14 daily visit counts, recent level vs earlier level, one-day-spike ratio
(max/median — spikes fade and are penalised), favourites share, session length,
age, a physics projection of the next 30 days vs the visits still needed, and the
platform drift measured on established (≥25k-visit) games, which reveals the week
kind. Weights (`weights.json`) fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts).

List length adapts to the week kind via drift: viral weeks pick 10, normal 7,
quiet 4. A week whose drift looks like "nothing broke out" outputs an empty list
— unless the model is very sure about a game (top p ≥ 0.5), which rescues a quiet
week landing just past the drift cutoff.

## Local score (official checker, 4 Des 2026 ~10:55 WIB)

9/13 public examples passed (bar 0.4 practice, 1.0 ex1): ex1 1.0000, p03 0.7654,
p05 0.4852, p07 0.5552, p08 0.8416, p09 0.6086, p10–p12 1.0000 (empty lists);
p01 0.0000, p02 0.1909, p04 0.2749, p06 0.3834. Mean 0.6235.
Leave-one-snapshot-out CV (honest estimate): mean 0.585, 8/12 passed.
Baselines from the rules: top-10 by last-day visits 0.064 (0/12), top-10 by total
visits 0.046 (0/12). Runtime at grader profile (1 CPU, largest case): 0.46 s,
91 MB — inside the 2 s / 1,024 MB caps. Two runs write byte-identical outputs.

## Run it

```sh
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

Pure Node 22 stdlib, no dependencies, no network, no clock, no randomness.

---

<sub>Entered on [make.fun](https://make.fun/?ref=6dbr02mm&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
