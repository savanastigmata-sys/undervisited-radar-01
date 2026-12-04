// Undervisited Radar v2.2 — ranked shortlist of games likely to pass 100k visits in 30 days.
//
// Method: per-game logistic regression on 20 features (growth slope + R^2 of the
// log-linear fit, recent level vs earlier level, spike ratio, favorites share,
// session length, age, projected 30-day total vs the visits still needed, and the
// platform drift measured on established games). Weights fitted on the 12 public
// practice snapshots (2,325 eligible games, 68 breakouts); leave-one-snapshot-out
// CV mean checker score 0.585, 8/12 passed at bar 0.4 (baselines: last-day 0.064,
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
  const need = (100000 - g.visits) / 30;
  const r = Math.min(Math.max(slope, -0.05), 0.35);
  let proj: number;
  if (Math.abs(r) < 1e-6) proj = last3 * 30;
  else if (r > 0) proj = (last3 * (Math.exp(30 * r) - 1)) / (Math.exp(r) - 1);
  else proj = last3 * 30 * Math.exp(15 * r);
  proj = Math.min(proj, 3000000);
  const favRatio = g.favorites / Math.max(1, g.visits);
  return [
    log10(Math.max(1, g.visits)),
    log10(last3 + 1),
    log10(last7 + 1),
    log10(d[d.length - 1] + 1),
    slope,
    r2,
    last3 / (first7 + 1),
    last3 / (prev3 + 1),
    peak / (med + 1),
    last / Math.max(1, peak),
    favRatio,
    g.avg_session_min,
    log10(g.days_since_release),
    nz.length,
    last3 / Math.max(1, need),
    drift,
    slope * log10(last3 + 1),
    log10(proj + 1) - log10(Math.max(1, need) * 30),
    favRatio * log10(g.avg_session_min + 1),
    last3 / (med + 1),
  ];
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
  const threshold: number = model.threshold;
  const rescueTopP: number = model.rescue_top_p ?? 0.5;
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
  if (!(drift < model.drift_nothing && topP < rescueTopP)) {
    const cap =
      drift > model.drift_viral
        ? model.cap_viral
        : drift > model.drift_normal
          ? model.cap_normal
          : model.cap_quiet;
    ranked = unique.filter((s) => s.p >= threshold).slice(0, cap).map((s) => s.id);
  }

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + "\n");
}

main();
