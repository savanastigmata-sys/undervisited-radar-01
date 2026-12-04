// Undervisited Radar v2.5b — ranked shortlist of games likely to pass 100k visits in 30 days.
//
// Method: per-game logistic regression on 22 features (growth slope + R^2 of the
// log-linear fit, recent level vs earlier level, spike ratio, favorites share,
// session length, age, projected 30-day total vs the visits still needed, recent
// acceleration, last-day share of the 14-day total, and the platform drift
// measured on established games). Weights fitted on the 12 public practice
// snapshots (2,325 eligible games, 68 breakouts); leave-one-snapshot-out CV mean
// checker score 0.666, 11/12 passed at bar 0.4 (baselines: last-day 0.064,
// total-visits 0.046, both 0/12). List length adapts to the week kind via drift:
// viral weeks pick 10, normal 7, quiet 4, nothing-broke-out weeks pick none.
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
// the empty-list gate is now conditioned on model confidence too — a week whose
// drift looks like "nothing" but whose top game scores p >= 0.5 is rescued and
// ranked normally (quiet cap). On practice data this changes nothing (nothing
// weeks top out at p 0.21-0.26); it only hedges a hidden quiet week landing just
// past the drift cutoff.
//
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
  ];
}

/** Finite-number fallback for model config: a missing/corrupt field degrades to the fitted default, never NaN. */
function num(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : fallback;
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
  const w: number[] = model.weights;
  const b: number = model.bias;
  const mu: number[] = model.mu;
  const sd: number[] = model.sd;
  // Scalar config validated with finite-number fallbacks (fitted defaults):
  // a weights.json with a missing/corrupt field degrades, never NaN.
  const threshold: number = num(model.threshold, 0.15);
  const rescueTopP: number = num(model.rescue_top_p, 0.5);
  const driftNothing: number = num(model.drift_nothing, -0.018);
  const driftViral: number = num(model.drift_viral, 0.02);
  const driftNormal: number = num(model.drift_normal, -0.005);
  const capViral: number = clampInt(num(model.cap_viral, 10), 0, 10);
  const capNormal: number = clampInt(num(model.cap_normal, 7), 0, 10);
  const capQuiet: number = clampInt(num(model.cap_quiet, 4), 0, 10);
  const drift = platformDrift(games);

  let ranked: string[] = [];
  // Score every eligible game first; the empty-list decision needs max p.
  const scored: Array<{ id: string; p: number }> = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const f = features(g, drift);
    let z = b;
    for (let k = 0; k < w.length; k++) z += w[k] * ((f[k] - mu[k]) / sd[k]);
    z = Math.min(Math.max(z, -30), 30);
    const p = 1 / (1 + Math.exp(-z));
    scored.push({ id: g.id, p });
  }
  scored.sort((a, c) => c.p - a.p || (a.id < c.id ? -1 : a.id > c.id ? 1 : 0));
  // A snapshot listing the same id twice would emit a repeated pick — one of
  // the rule-named wrong programs (RULES.txt). Keep the highest-p occurrence.
  const seen = new Set<string>();
  const unique = scored.filter((s) => {
    if (seen.has(s.id)) return false;
    seen.add(s.id);
    return true;
  });
  const topP = unique.length > 0 ? unique[0].p : 0;
  // Nothing-broke-out week: output [] — unless the model is very sure about a
  // game (rescue), which hedges a quiet week landing just past the drift cutoff.
  if (!(drift < driftNothing && topP < rescueTopP)) {
    const cap =
      drift > driftViral
        ? capViral
        : drift > driftNormal
          ? capNormal
          : capQuiet;
    ranked = unique.filter((s) => s.p >= threshold).slice(0, cap).map((s) => s.id);
  }
  // Hard bound: never emit more than 10 picks — eleven picks is a rule-named
  // wrong program (RULES.txt), whatever the weights file says.
  ranked = ranked.slice(0, 10);

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + "\n");
}

main();
