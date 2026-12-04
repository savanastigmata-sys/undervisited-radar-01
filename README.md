# undervisited-radar-01

[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/savanastigmata-sys/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/savanastigmata-sys/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for **Undervisited Radar: Rank the Next Roblox Breakout** ($500, make.fun).
Reads one snapshot of game records from `/input/<id>.in`, writes a ranked shortlist
of at most 10 game ids (under 25,000 visits) most likely to pass 100,000 visits
within the next 30 days to `/output/<id>.out`.

## Method (v2.5b)

Per-game logistic regression on 22 features: log-linear growth slope and R² of the
14 daily visit counts, recent level vs earlier level, one-day-spike ratio
(max/median — spikes fade and are penalised), favourites share, session length,
age, a physics projection of the next 30 days vs the visits still needed, recent
acceleration (slope over the last 7 days minus slope over the first 7), the last
day's share of the 14-day total, and the platform drift measured on established
(≥25k-visit) games, which reveals the week kind. Weights (`weights.json`) fitted
on the 12 public practice snapshots (2,325 eligible games, 68 breakouts).

Two fixes drive the gain over v2.4: the growth slope is shrunk by data support
(slope × min(nonzero-days, 7)/7 — a slope from 2 nonzero days is noise with
r² = 1.00 by construction), and session length enters as log(minutes) so a
50-minute session can no longer dominate the ranking on its own.

List length adapts to the week kind via drift: viral weeks pick 10, normal 7,
quiet 4. A week whose drift looks like "nothing broke out" outputs an empty list
— unless the model is very sure about a game (top p ≥ 0.5), which rescues a quiet
week landing just past the drift cutoff.

Hardening (v2.3–v2.4, recorded rebuild): an empty daily series can no longer leak
NaN into a score (guarded `last`); scalar model config is read through
finite-number fallbacks to the fitted defaults; list caps are clamped to [0, 10]
and the output has a hard 10-pick bound — eleven picks is a rule-named wrong
program.

## Local score (official checker, v2.5b, 4 Des 2026 ~13:05 WIB)

12/13 public examples passed (bar 0.4 practice, 1.0 ex1): ex1 1.0000, p02 0.4693,
p03 0.7654, p04 0.5710, p05 0.6106, p06 0.5912, p07 0.5587, p08 0.8669,
p09 0.8263, p10–p12 1.0000 (empty lists); only p01 0.0000 fails — its first
breakout needs rank #1 against two stronger-signal games and its second sits at
rank 48, out of reach in every variant tried (~35). Mean 0.712.
Leave-one-snapshot-out CV (honest estimate): mean 0.666, 11/12 passed.
Baselines from the rules: top-10 by last-day visits 0.064 (0/12), top-10 by total
visits 0.046 (0/12). Runtime at grader profile (1 CPU, largest case): 0.20 s,
83 MB — inside the 2 s / 1,024 MB caps. Two runs write byte-identical outputs.

## Run it

```sh
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

Pure Node 22 stdlib, no dependencies, no network, no clock, no randomness.

---

<sub>Entered on [make.fun](https://make.fun/?ref=6dbr02mm&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
