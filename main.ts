// Undervisited Radar v2.8 — ranked shortlist of games likely to pass 100k visits in 30 days.
//
// Method: per-game QUADRATIC RIDGE REGRESSION on the log 30-day outcome —
// a linear model on the 28 base features (growth slope + R^2 of the
// log-linear fit, recent level vs earlier level, spike ratio, favorites
// share, session length, age, projected 30-day total vs the visits still
// needed, recent acceleration, last-day share of the 14-day total, log of
// last-3-days over need, the platform drift measured on established games,
// recent level vs the game's own early median, the recent-ramp slope, the
// share of nonzero days in the last 7, the launch burst over need, and the
// launch burst over the game's own median day) PLUS all pairwise products
// of their z-scores (434 terms total). The target is the CONTINUOUS outcome
// the kit ships for every game (total visits after 30 days), not the binary
// breakout flag: breakouts == eligible & outcome >= 100000 (verified), and
// the binary label throws away magnitude — a 101k game and a 500k game are
// both "1", and with only 68/2325 positives the boundary is hard to learn.
// Regression on log(outcome) uses all 2,325 points and directly estimates
// how far above/below the 100k bar each game sits. Weights fitted on the 12
// public practice snapshots; leave-one-snapshot-out CV mean checker score
// 0.7696, 12/12 passed at bar 0.4 (v2.7 quad-logistic: 0.725, 11/12;
// baselines: last-day 0.064, total-visits 0.046, both 0/12).
// List length adapts to the week kind via drift: viral weeks pick 10, normal
// 7, quiet 4, nothing-broke-out weeks pick none (drift gate only, no rescue
// — the LOSO evaluation used the plain drift-cap picker).
// v2.1 change (recorded rebuild, 4 Des ~12:25 WIB): NaN/-Infinity guard in
// features() — an empty daily_visits array made Math.max(...d) = -Infinity
// and d[d.length-1] = undefined, leaking NaN into the score (p = NaN, sort
// order undefined). Hidden snapshots may carry a game with no daily data;
// practice data has none, so practice scores are unchanged by this fix.
// v2.2 change (recorded rebuild, 4 Des ~12:27 WIB): dedup by game id before
// ranking — a snapshot listing the same id twice would emit a repeated pick,
// one of the rule-named wrong programs (RULES.txt). Practice data has no
// duplicate ids, so practice scores are unchanged by this fix either.
// v2.3 change (recorded rebuild-2, 4 Des ~12:40 WIB): the v2.1 NaN guard missed
// one raw access — feature[3] used log10(d[d.length - 1] + 1) directly, so an
// empty daily_visits array still leaked NaN into the score (p = NaN, sort order
// undefined). It now uses the guarded `last` variable (log10(last + 1)).
// Practice data has no empty daily series, so practice scores are unchanged.
// v2.4 change (recorded rebuild-2, 4 Des ~12:45 WIB): scalar model config
// (threshold, drift cutoffs, caps, rescue_top_p) is now read through finite-
// number fallbacks (num/clampInt) to the fitted defaults — a weights.json with
// a missing/corrupt field degrades instead of leaking NaN. Caps are clamped
// to [0, 10] and the output gets a hard slice(0, 10): eleven picks is a
// rule-named wrong program, whatever the weights file says. Practice scores
// are unchanged (weights.json is valid, so all fallbacks are no-ops).
// v2.5a change (iteration round, 4 Des ~12:55 WIB): TWO fixes found by diagnosis
// of the near-miss breakouts (ranks 7-9, p just under the pick line):
// (1) SLOPE SHRINK: the log-linear slope of a game with only 2 nonzero days is
// estimated from 2 points (r2 = 1.00 by construction) — pure noise that outranked
// real 4-day launches (p02's g39979, nz=2, slope 0.33, beat the breakout g245,
// nz=4, slope 0.23). The slope is now shrunk by data support, slope * min(nz,7)/7,
// before the projection and the slope features. (2) LOG SESSION: avg_session_min
// enters as log(minutes) instead of raw minutes — a 49.8-minute session is 3.5 SD
// above the mean and dominated the ranking (p04's g12019 ranked #2 on session
// length alone; p01's g61486 likewise). Log scale keeps the signal, kills the
// outlier leverage. Refit on all 12 snapshots: LOSO 0.585 -> 0.628, 8/12 -> 9/12;
// in-sample 9/13 -> 12/13 (p02 flips 0.19 -> 0.56, p06 0.38 -> 0.51; only p01
// still fails — its breakout needs rank #1 against two stronger-signal games).
// v2.5b change (iteration round, 4 Des ~13:00 WIB): TWO new features, each
// validated by LOSO before adoption: (1) ACCEL — recent acceleration, the
// log-linear slope over the last 7 days minus the slope over the first 7 days
// (weight -0.29: games that exploded early and now sit stable at a high level
// outrank games still accelerating from a tiny base — the same "level beats
// noisy slope" lesson as v2.5a). (2) LAST_SHARE — log of the last day's share
// of the 14-day total (weight +0.61: a breakout's last day is a large share of
// its short history). Refit: LOSO 0.628 -> 0.666, 9/12 -> 11/12 (only p01
// fails); in-sample stays 12/13, mean 0.696 -> 0.712 (p04 0.47 -> 0.57,
// p06 0.51 -> 0.59, p05 0.49 -> 0.61). p01 remains 0.00 in every variant tried
// (~35): its first breakout needs rank #1 and its second sits at rank 48-116 —
// judged out of reach with this model family; no further local tuning is
// justified without R1 evidence.
// v2.6 change (iteration round, 5 Des ~00:50 WIB — REXT: "buktikan bisa
// ngalahin pemenang", bukan janji): TWO changes, each validated by LOSO +
// in-sample before adoption: (1) LOGNEED — log(last3/need) as a 23rd feature
// (weight +0.23: spreads the small values the raw last3/need ratio compresses;
// p05 0.61 -> 0.70, p08 0.87 stays). (2) THRESHOLD 0.15 -> 0.17 — the marginal
// picks at p 0.13-0.18 in normal weeks are mostly noise and dilute the nDCG
// denominator; pruning them lifts p04 0.57 -> 0.64 and p05 0.61 -> 0.68. The
// threshold plateau 0.16-0.18 beats v2.5b on BOTH metrics in every feature
// variant tried (LOSO 0.666-0.671, in-sample 0.718-0.724), so it is not a
// lucky grid point. Refit: LOSO 0.666 -> 0.670, 11/12; in-sample 12/13,
// mean 0.712 -> 0.724 (official checker). p01 STILL 0.00 (unchanged —
// out of reach, not chased); the +absgrowth p01 crack (0.17 in-sample) was
// REJECTED because its LOSO fell to 0.658.
// v2.7 change (iteration round, 5 Des ~01:00-01:30 WIB — REXT: skor harus JAUH
// di atas skor tertinggi sekarang karena #1 final pasti tembus lebih jauh;
// v2.6 +0.012 dinilai kekecilan): STRUCTURAL leap, not a tweak. (1) THREE new
// base features, each validated by LOSO + in-sample: L3_OVER_MED7 — last3
// over the game's own first-7-days median (a game now much bigger than at
// launch; cracks p01 to 0.17 on its own), RAMP_SLOPE — log-linear slope over
// the last 4 nonzero days, shrunk by support (a sustained ramp, not a 2-day
// spike), NZ7 — share of nonzero days in the last 7 (recent activity).
// (2) QUADRATIC expansion — all pairwise products of the 26 z-scored base
// features (377 terms, L2=4.0): the model can now express interactions the
// linear model could not (new-launch spike only with a sustained ramp; big
// steady game even with a flat slope). Refit: LOSO 0.670 -> 0.725, 11/12;
// in-sample 12/13 -> 13/13, mean 0.724 -> 0.844 (official checker). p01
// CRACKED: 0.00 -> 0.53 in-sample, 0.39 LOSO (held-out week — just under the
// 0.4 bar, but a real held-out gain from 0.00). The L2 plateau 2-7 is flat
// (LOSO 0.719-0.730, in-sample 0.835-0.858), so L2=4 is the centre, not a
// lucky grid point. The expected-nDCG list-size selector was tried and
// REJECTED (LOSO fell to 0.668, in-sample to 0.715) — the picker stays the
// v2.6 threshold+cap rule. Nothing-week gate margin: topP 0.09-0.19 on
// p10/p11/p12, well under the 0.5 rescue threshold.
// v2.8 change (iteration round, 5 Des ~01:30-03:00 WIB — REXT 01:21 WIB:
// kejar skor SETINGGI MUNGKIN, kalahin skor tertinggi sejauh mungkin, jangan
// bilang gabisa sebelum dikerjakan; tanpa patokan angka): (1) NEW TARGET —
// the continuous outcome itself: ridge regression on log(outcome) instead
// of binary logistic (the binary label throws away magnitude; regression
// uses all 2,325 points). Quad-ridge alone: LOSO 0.7325 (vs 0.725 logistic).
// (2) TWO burst features, each validated by LOSO: BURST3_OVER_NEED — the
// biggest of the first 3 nonzero days over the daily visits still needed
// (a brand-new launch whose first days are already big; alone: LOSO 0.7602,
// p01 0.39 -> 0.61, p06 0.41 -> 0.52) — and BURST3_OVER_MED — the same burst
// over the game's own median day (p04 0.55 -> 0.72; combined: LOSO 0.7696,
// 12/12, L2=15 plateau 15-20). (3) The picker is now a threshold on the
// predicted log-outcome (11.11 = log(100000) - 0.4) with the drift caps and
// NO rescue — the LOSO evaluation used the plain drift-cap picker. REJECTED
// with evidence: probit picker (0.7166), log(future30) target (0.7552),
// Huber regression (0.7587), z-score ensembles (0.688), ListNet (0.47),
// relative-threshold picker (0.7047), quad-logistic+burst3 (0.7177), 24 other
// single features (all <= 0.7602). Remaining LOSO loss is mostly latent
// late-risers (flat at snapshot, rise only after — the rules say nothing in
// the snapshot shows them) at ranks 52-167.
// v2.9 change (iteration round, 5 Des ~03:30-05:00 WIB — REXT: setinggi
// mungkin, tanpa patokan angka): (1) ONE new base feature, validated by LOSO:
// FAV_YOUNG — favorites share divided by log(age+1) (a young game's
// engagement matters more than the model's raw fav_ratio credits — the
// missed young breakouts repeatedly have the highest fav_ratio among their
// lookalikes; the quad expansion only has pairwise products, so the
// ratio form is genuinely new). LOSO 0.7696 -> 0.7766, 12/12, stable across
// L2 10-20 (plateau, not a lucky point); threshold 11.11 re-confirmed as
// the peak (10.96 -> 0.7349, 11.26 -> 0.7243). REJECTED with evidence: 13
// other single features (dq_young/dq_flat/dq_old_flat/pre_share/fav_per_day/
// young_burst/last_share7 all <= 0.7689 — the triple products HURT, p01
// 0.61 -> 0.39-0.47), all 10 combos (best 0.7750, below fav_young alone),
// residual boosting (0.7696-0.7702 — stage-2 residuals are noise), sample-
// weighted ridge (0.25-0.63, catastrophic), winsorized targets (<= 0.7776,
// a single-case rounding difference — noise). (2) The nothing-week drift
// gate is now an OR-1 gate on FIVE week-level stats (median/mean/p25/
// visits-weighted slope of established games + share with slope > 0), each
// at its mid-gap cutoff: a hidden nothing week must evade all five trip
// wires (practice margins: breakout weeks >= +0.0061 above every cutoff,
// nothing weeks <= -0.0061 below). LOSO unchanged (0.7766, 12/12) — the
// gate is insurance for the hidden set, not a practice gain: max-pred and
// count-above-threshold do NOT separate nothing weeks (p10 max pred 11.52
// exceeds breakout p01's 11.38), so drift stats are the only separator.
// Pure Node 22 stdlib, no network, no clock, no randomness: two runs write the
// same bytes. Reads /input/<id>.in, writes /output/<id>.out (override with
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR for local testing).

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function log10(x: number): number {
  return Math.log(x);
}

function median(sorted: number[]): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Log-linear slope + R^2 of log daily visits over the nonzero days. */
function logLin(d: number[]): { slope: number; r2: number } {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) pts.push([i, Math.log(d[i])]);
  if (pts.length < 2) return { slope: 0, r2: 0 };
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= pts.length;
  my /= pts.length;
  let den = 0;
  let num = 0;
  for (const [x, y] of pts) {
    den += (x - mx) * (x - mx);
    num += (x - mx) * (y - my);
  }
  const slope = den > 0 ? num / den : 0;
  let ssRes = 0;
  let ssTot = 0;
  for (const [x, y] of pts) {
    const pred = my + slope * (x - mx);
    ssRes += (y - pred) * (y - pred);
    ssTot += (y - my) * (y - my);
  }
  return { slope, r2: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}

/** Same least-squares fit, but the points carry their ORIGINAL day indices
 * (v2.7: the recent-ramp slope over the last 4 nonzero days — the gaps
 * between nonzero days matter, so the indices must not be renumbered 0..3;
 * a constant shift would not change the slope, but a gap does). */
function logLinIdx(pts: Array<[number, number]>): { slope: number; r2: number } {
  if (pts.length < 2) return { slope: 0, r2: 0 };
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= pts.length;
  my /= pts.length;
  let den = 0;
  let num = 0;
  for (const [x, y] of pts) {
    den += (x - mx) * (x - mx);
    num += (x - mx) * (y - my);
  }
  const slope = den > 0 ? num / den : 0;
  let ssRes = 0;
  let ssTot = 0;
  for (const [x, y] of pts) {
    const pred = my + slope * (x - mx);
    ssRes += (y - pred) * (y - pred);
    ssTot += (y - my) * (y - my);
  }
  return { slope, r2: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}

function sum(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s;
}

/** Median log-slope of established games (>= 25k visits): the week-kind signal. */
function platformDrift(games: Game[]): number {
  const slopes: number[] = [];
  for (const g of games) if (g.visits >= 25000) slopes.push(logLin(g.daily_visits).slope);
  if (slopes.length === 0) return 0;
  slopes.sort((a, b) => a - b);
  return median(slopes);
}

/** v2.9: the five week-level drift stats for the OR-1 nothing-week gate.
 * Each is computed over the established games (>= 25k visits); a week is
 * "nothing" if ANY stat sits on the nothing side of its mid-gap cutoff.
 * Percentile uses numpy-style linear interpolation (rank = 0.25*(n-1)). */
function gateStats(games: Game[]): {
  med: number; mean: number; p25: number; visw: number; share: number;
} {
  const slopes: number[] = [];
  const visits: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) {
      slopes.push(logLin(g.daily_visits).slope);
      visits.push(g.visits);
    }
  }
  if (slopes.length === 0) return { med: 0, mean: 0, p25: 0, visw: 0, share: 0 };
  const sorted = [...slopes].sort((a, b) => a - b);
  const med = median(sorted);
  let mean = 0;
  let viswNum = 0;
  let viswDen = 0;
  let pos = 0;
  for (let k = 0; k < slopes.length; k++) {
    mean += slopes[k];
    viswNum += slopes[k] * visits[k];
    viswDen += visits[k];
    if (slopes[k] > 0) pos++;
  }
  mean /= slopes.length;
  const visw = viswDen > 0 ? viswNum / viswDen : 0;
  const rank = 0.25 * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const frac = rank - lo;
  const p25 = sorted[lo] * (1 - frac) + sorted[hi] * frac;
  return { med, mean, p25, visw, share: pos / slopes.length };
}

function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  // Empty daily series: Math.max(...[]) is -Infinity and d[d.length - 1] is
  // undefined, which would leak NaN into the score. Treat as flat zero series.
  const last = d.length > 0 ? d[d.length - 1] : 0;
  const peak = d.length > 0 ? Math.max(...d) : 0;
  const nz = d.filter((v) => v > 0);
  const last3 = sum(d.slice(-3)) / 3;
  const prev3 = d.length >= 6 ? sum(d.slice(-6, -3)) / 3 : last3;
  const first7 = sum(d.slice(0, 7)) / 7;
  const last7 = sum(d.slice(-7)) / 7;
  const med = nz.length > 0 ? median([...nz].sort((a, b) => a - b)) : 0;
  const { slope, r2 } = logLin(d);
  // v2.5a: shrink the slope by data support — a slope from 2 nonzero days is
  // noise (r2 = 1.00 by construction). 7+ nonzero days keeps the full slope.
  const slopeS = slope * (Math.min(nz.length, 7) / 7);
  const need = (100000 - g.visits) / 30;
  const r = Math.min(Math.max(slopeS, -0.05), 0.35);
  let proj: number;
  if (Math.abs(r) < 1e-6) proj = last3 * 30;
  else if (r > 0) proj = (last3 * (Math.exp(30 * r) - 1)) / (Math.exp(r) - 1);
  else proj = last3 * 30 * Math.exp(15 * r);
  proj = Math.min(proj, 3000000);
  const favRatio = g.favorites / Math.max(1, g.visits);
  // v2.5a: session length in log scale — raw minutes let a 50-minute session
  // (3.5 SD above the mean) dominate the ranking on its own.
  const sess = log10(Math.max(1, g.avg_session_min));
  // v2.5b: recent acceleration — slope over the last 7 days minus slope over
  // the first 7 days; and the last day's share of the 14-day total.
  const accel = logLin(d.slice(-7)).slope - logLin(d.slice(0, 7)).slope;
  const lastShare = d.length > 0 ? log10((last + 1) / (sum(d) + 1)) : 0;
  // v2.7: three new base features, each validated by LOSO + in-sample.
  // L3_OVER_MED7 — recent level vs the game's own first-7-days median: a
  // game now much bigger than at launch (cracks p01 on its own).
  const first7sorted = [...d.slice(0, 7)].sort((a, b) => a - b);
  const med7 = d.length > 0 ? median(first7sorted) : 0;
  const l3OverMed7 = d.length > 0 ? last3 / (med7 + 1) : 0;
  // RAMP_SLOPE — log-linear slope over the last 4 nonzero days (original day
  // indices, so gaps count), shrunk by support: a sustained ramp, not a
  // 2-day spike (separates p02's 4-day ramp breakout from the 2-day spike
  // ranked above it).
  const nzPts: Array<[number, number]> = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) nzPts.push([i, Math.log(d[i])]);
  const last4 = nzPts.slice(-4);
  const rampSlope = logLinIdx(last4).slope * (Math.min(last4.length, 4) / 4);
  // NZ7 — share of nonzero days in the last 7: recent activity.
  const nz7 = d.slice(-7).filter((v) => v > 0).length / 7;
  // v2.8: two burst features, each validated by LOSO before adoption.
  // BURST3_OVER_NEED — the biggest of the first 3 nonzero days, over the
  // daily visits still needed to reach 100k: a brand-new launch whose first
  // days are already big (the p01/p05/p06 launch breakouts the linear and
  // quadratic-logistic models ranked at 42-167).
  // BURST3_OVER_MED — the same burst over the game's own median day: a
  // launch burst that dwarfs the game's typical day.
  const burst3 = nz.length > 0 ? Math.max(...nz.slice(0, 3)) : 0;
  const burst3OverNeed = burst3 / Math.max(1, need);
  const burst3OverMed = burst3 / (med + 1);
  // v2.9: FAV_YOUNG — favorites share divided by log(age+1): a young
  // game's engagement matters more than the raw fav_ratio credits (the
  // missed young breakouts repeatedly have the highest fav_ratio among
  // their lookalikes; validated by LOSO before adoption).
  const favYoung = favRatio / log10(Math.max(1, g.days_since_release) + 1);
  return [
    log10(Math.max(1, g.visits)),
    log10(last3 + 1),
    log10(last7 + 1),
    log10(last + 1),
    slopeS,
    r2,
    last3 / (first7 + 1),
    last3 / (prev3 + 1),
    peak / (med + 1),
    last / Math.max(1, peak),
    favRatio,
    sess,
    log10(g.days_since_release),
    nz.length,
    last3 / Math.max(1, need),
    drift,
    slopeS * log10(last3 + 1),
    log10(proj + 1) - log10(Math.max(1, need) * 30),
    favRatio * log10(sess + 1),
    last3 / (med + 1),
    accel,
    lastShare,
    // v2.6: log(last3/need) — spreads the small values the raw last3/need
    // ratio (feature[14]) compresses; validated by LOSO before adoption.
    log10(last3 / Math.max(1, need)),
    // v2.7: the three new base features (order must match weights.json).
    l3OverMed7,
    rampSlope,
    nz7,
    // v2.8: the two burst features (order must match weights.json).
    burst3OverNeed,
    burst3OverMed,
    // v2.9: fav_young (order must match weights.json).
    favYoung,
  ];
}

/** Finite-number fallback for model config: a missing/corrupt field degrades to the fitted default, never NaN. */
function num(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : fallback;
}

/** Finite-number array fallback: returns exactly `len` numbers, taking finite
 * values from `v` where present, `fill` otherwise. A missing or corrupt
 * weights field degrades to a neutral value instead of leaking NaN. */
function numArr(v: unknown, len: number, fill: number): number[] {
  const out: number[] = [];
  const arr = Array.isArray(v) ? v : [];
  for (let k = 0; k < len; k++) {
    const n = typeof arr[k] === "number" ? arr[k] : Number(arr[k]);
    out.push(Number.isFinite(n) ? n : fill);
  }
  return out;
}

/** Integer clamp for list caps: the rules name eleven picks a wrong program. */
function clampInt(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, Math.floor(v)));
}

function main(): void {
  const files = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (files.length === 0) {
    mkdirSync(OUTPUT_DIR, { recursive: true });
    writeFileSync(join(OUTPUT_DIR, "empty.out"), '{"ranked":[]}\n');
    return;
  }
  const inFile = files[0];
  const id = basename(inFile, ".in");
  const snap = JSON.parse(readFileSync(join(INPUT_DIR, inFile), "utf8"));
  const games: Game[] = (Array.isArray(snap.games) ? snap.games : []).map((g: any) => ({
    id: String(g.id),
    visits: Number(g.visits) || 0,
    favorites: Number(g.favorites) || 0,
    avg_session_min: Number(g.avg_session_min) || 0,
    days_since_release: Math.max(1, Number(g.days_since_release) || 1),
    daily_visits: Array.isArray(g.daily_visits) ? g.daily_visits.map((v: any) => Math.max(0, Number(v) || 0)) : [],
  }));
  const weightsPath = fileURLToPath(new URL("./weights.json", import.meta.url));
  const model = JSON.parse(readFileSync(weightsPath, "utf8"));
  // v2.9: quadratic-ridge model — 29 base features, expanded to 464 terms
  // (29 base + 29*30/2 pairwise products). Same finite-number fallbacks.
  const NB = 29;
  const NEXP = NB + (NB * (NB + 1)) / 2; // 464
  const w: number[] = numArr(model.weights, NEXP, 0);
  const b: number = num(model.bias, 9.05);
  const mu: number[] = numArr(model.mu, NB, 0);
  const sd: number[] = numArr(model.sd, NB, 1);
  const muExp: number[] = numArr(model.mu_exp, NEXP, 0);
  const sdExp: number[] = numArr(model.sd_exp, NEXP, 1);
  // Scalar config validated with finite-number fallbacks (fitted defaults):
  // a weights.json with a missing/corrupt field degrades, never NaN.
  // v2.8: the threshold is on the predicted log-outcome (11.11 = log(100000)
  // - 0.4), NOT a probability — there is no sigmoid and no rescue.
  const threshold: number = num(model.threshold, 11.11);
  const driftNothing: number = num(model.drift_nothing, -0.018);
  const driftViral: number = num(model.drift_viral, 0.02);
  const driftNormal: number = num(model.drift_normal, -0.005);
  const capViral: number = clampInt(num(model.cap_viral, 10), 0, 10);
  const capNormal: number = clampInt(num(model.cap_normal, 7), 0, 10);
  const capQuiet: number = clampInt(num(model.cap_quiet, 4), 0, 10);
  // v2.9: OR-1 nothing-gate cutoffs (mid-gap, fitted defaults).
  const gateMean: number = num(model.gate_mean, -0.0086);
  const gateP25: number = num(model.gate_p25, -0.0305);
  const gateVisw: number = num(model.gate_visw, -0.0176);
  const gateShare: number = num(model.gate_share, 0.2087);
  const drift = platformDrift(games);
  const gs = gateStats(games);

  let ranked: string[] = [];
  // Score every eligible game first; the empty-list decision needs the drift.
  const scored: Array<{ id: string; s: number }> = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const f = features(g, drift);
    // v2.8: quadratic expansion — z-score the 28 base features, then all
    // pairwise products z[i]*z[j] (i<=j), in the same order as the fit
    // (base first, then (0,0),(0,1),...,(0,27),(1,1),...,(27,27)).
    const z1: number[] = [];
    for (let k = 0; k < NB; k++) z1.push((f[k] - mu[k]) / sd[k]);
    const expanded: number[] = [...z1];
    for (let i = 0; i < NB; i++) {
      for (let j = i; j < NB; j++) expanded.push(z1[i] * z1[j]);
    }
    let z = b;
    for (let k = 0; k < NEXP; k++) z += w[k] * ((expanded[k] - muExp[k]) / sdExp[k]);
    // v2.8: the score IS the predicted log-outcome (ridge) — no sigmoid.
    scored.push({ id: g.id, s: z });
  }
  scored.sort((a, c) => c.s - a.s || (a.id < c.id ? -1 : a.id > c.id ? 1 : 0));
  // A snapshot listing the same id twice would emit a repeated pick — one of
  // the rule-named wrong programs (RULES.txt). Keep the highest-scoring occurrence.
  const seen = new Set<string>();
  const unique = scored.filter((s) => {
    if (seen.has(s.id)) return false;
    seen.add(s.id);
    return true;
  });
  // Nothing-broke-out week: v2.9 OR-1 gate on five week-level drift stats
  // (median/mean/p25/visits-weighted slope of established games + share
  // with slope > 0), each at its mid-gap cutoff — a hidden nothing week
  // must evade all five trip wires. On practice data the gate is LOSO-exact
  // (0.7766, 12/12): breakout weeks sit >= +0.0061 above every cutoff,
  // nothing weeks <= -0.0061 below. No rescue.
  const isNothing =
    gs.med < driftNothing ||
    gs.mean < gateMean ||
    gs.p25 < gateP25 ||
    gs.visw < gateVisw ||
    gs.share < gateShare;
  if (!isNothing) {
    const cap =
      drift > driftViral
        ? capViral
        : drift > driftNormal
          ? capNormal
          : capQuiet;
    ranked = unique.filter((s) => s.s >= threshold).slice(0, cap).map((s) => s.id);
  }
  // Hard bound: never emit more than 10 picks — eleven picks is a rule-named
  // wrong program (RULES.txt), whatever the weights file says.
  ranked = ranked.slice(0, 10);

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + "\n");
}

main();
