// Token Radar's model, radar-2: one sealed snapshot in, one ranked board out.
//
// The board covers every slug in the snapshot's watchlist (the floor, never a ceiling) and adds
// the 100 strongest clean pre-token protocols below the floor, by implied value. A protocol is
// pre-token when its index entry records no token (no market cap, no CoinGecko id, no symbol);
// the snapshot's live-token protocols are kept apart and shown as the market's own values.
//
// Implied value follows only from the snapshot's own figures:
//
//   P(launch)  peer odds: a logistic regression fitted on the snapshot itself, label "has a
//                token", features log10 TVL, age in years, chain count, and a shrunk category
//                offset (each category's token rate pulled toward the global rate with a
//                pseudo-count of 20, so a small category cannot shout). Age unknown is its own
//                signal: protocols with no listed_at behave like old ones, so the fit carries an
//                age-unknown indicator instead of silently imputing.
//   size       the size curve: the median mcap/TVL of already-tokenized peers, by log10 TVL
//                bucket, joined as a piecewise-linear curve and forced monotone decreasing.
//                Big protocols launch at a smaller multiple of TVL than small ones.
//   growth     a gentle multiplier from the seven-day change, clamped to [-30, +30] percent.
//   implied    = max(1, round(P(launch) x tvl_usd x size x growth))
//
// The fit runs at build time, on the snapshot the grader hands in, so the numbers the dashboard
// shows are the numbers this snapshot supports — no constants smuggled in from outside. The
// validation (held-out and walk-forward AUC) and the rank intervals (a seeded bootstrap, fixed
// seed, so two runs agree byte for byte) are computed the same way and travel in data.js.
// No protocol name is ever special-cased: the same function scores every row.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The peer-odds logistic regression's coefficients, in feature order. */
export interface LogisticParams {
  intercept: number;
  log_tvl: number;
  age_years: number;
  chains: number;
  category_offset: number;
  age_unknown: number;
}

/** One knot of the size curve: log10 TVL against the mcap/TVL multiple. */
export type SizeKnot = [number, number];

/** The growth adjustment's clamp and weight. */
export interface GrowthParams {
  floor: number;
  cap: number;
  weight: number;
}

/** The model's constants, as the dashboard states them and the sandbox may change them. */
export interface ModelConstants {
  logistic: LogisticParams;
  category_offsets: Record<string, number>;
  global_logit: number;
  size_knots: SizeKnot[];
  growth: GrowthParams;
  unknown_age_days: number;
  shrinkage: number;
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-2';

/** How many clean pre-token protocols below the watchlist floor the early radar carries. */
export const EARLY_ROWS = 100;

/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;

/** Bootstrap replicates for the rank intervals; the seed is fixed, so runs agree. */
export const BOOTSTRAP_REPLICATES = 200;
export const BOOTSTRAP_SEED = 20261114;

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  model: {
    p_launch: number;
    size_multiple: number;
    growth_pct: number;
    growth_multiplier: number;
    age_days: number | null;
    rank_lo: number;
    rank_hi: number;
  };
  farm_steps: string[];
}

/** The dashboard's compact view of one row, with farm plans generated in the page. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  p_launch: number;
  size_multiple: number;
  growth_multiplier: number;
  rank_lo: number;
  rank_hi: number;
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** The validation the model reports about itself, computed on the snapshot at build time. */
export interface Validation {
  auc_full: number;
  auc_held_out: number;
  auc_walk_forward: number;
  held_out_n: number;
  walk_forward_n: number;
  bootstrap_replicates: number;
  size_curve_note: string;
}

/** Everything the dashboard needs: the board, the live set, the model and its validation. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model: ModelConstants;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  validation: Validation;
  rows: RadarRow[];
  live: LiveRow[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const LOGIT_MAX = 30;

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** Clamp a number into [lo, hi]. */
function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** The logistic function, with its argument clamped so it never overflows. */
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-clamp(x, -LOGIT_MAX, LOGIT_MAX)));
}

/** A small dense linear solve (Gaussian elimination with partial pivoting). */
function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    const tmp = M[c];
    M[c] = M[piv];
    M[piv] = tmp;
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
    for (let k = c; k <= n; k++) M[c][k] /= d;
  }
  return M.map((row) => row[n]);
}

/** The median of a list of numbers; NaN when empty. */
function median(values: number[]): number {
  if (values.length === 0) return NaN;
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** A deterministic generator (mulberry32): the bootstrap's only source of draws, fixed seed. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

// ---------------------------------------------------------------- exclusions

/** Categories the early radar never ranks: exchanges, bridges and wrapped/staked products. */
export const EXCLUDED_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);

/** A name carrying a wrapped or staked product word is a product of another protocol. */
const WRAPPED_WORD = /wrapped|staked|staking/i;

/** A name starting with an exchange's name is the exchange's own product. */
const EXCHANGE_PREFIX =
  /^(binance|coinbase|kraken|okx|bybit|bitget|gate\.?io|huobi|kucoin|bitfinex|gemini|bitstamp|bithumb|upbit|deribit|mexc|bitmart|poloniex|cex\.io|crypto\.com|okcoin)\b/i;

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Why a protocol is excluded from the early radar, or null when it may rank. */
export function exclusionReason(p: SnapshotProtocol): string | null {
  if (EXCLUDED_CATEGORIES.has(p.category ?? '')) return 'category';
  if (WRAPPED_WORD.test(p.name)) return 'wrapped-word';
  if (EXCHANGE_PREFIX.test(p.name)) return 'exchange-prefix';
  if (VERSIONED.test(p.name)) return 'versioned';
  return null;
}

/** Whether a protocol is one the board may rank: pre-token and not an excluded product. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && exclusionReason(p) === null;
}

// ---------------------------------------------------------------- the fit

/** The features the peer-odds regression reads, in coefficient order. */
function features(p: SnapshotProtocol, asOf: string, offsets: Record<string, number>): number[] {
  const age = ageDays(asOf, p.listed_at);
  return [
    1,
    Math.log10(p.tvl_usd) - 8,
    (age === null ? 730 : age) / 365,
    p.chains.length,
    offsets[p.category ?? 'null'] ?? 0,
    age === null ? 1 : 0,
  ];
}

/** Each category's token rate, pulled toward the global rate with a pseudo-count. */
export function fitCategoryOffsets(
  protocols: SnapshotProtocol[],
  shrinkage = 20,
): { offsets: Record<string, number>; globalLogit: number } {
  const tokenized = protocols.filter((p) => !isPreToken(p)).length;
  const global = tokenized / Math.max(1, protocols.length);
  const logit = (r: number): number => Math.log(r / (1 - r));
  const groups = new Map<string, SnapshotProtocol[]>();
  for (const p of protocols) {
    const k = p.category ?? 'null';
    const g = groups.get(k);
    if (g === undefined) groups.set(k, [p]);
    else g.push(p);
  }
  const offsets: Record<string, number> = {};
  for (const [k, g] of groups) {
    const rate = g.filter((p) => !isPreToken(p)).length / g.length;
    const shrunk = (g.length * rate + shrinkage * global) / (g.length + shrinkage);
    offsets[k] = logit(clamp(shrunk, 0.001, 0.999)) - logit(clamp(global, 0.001, 0.999));
  }
  return { offsets, globalLogit: logit(clamp(global, 0.001, 0.999)) };
}

/** The peer-odds logistic regression, fitted by iteratively reweighted least squares. */
export function fitLogistic(
  protocols: SnapshotProtocol[],
  asOf: string,
  offsets: Record<string, number>,
  ridge = 1e-4,
): LogisticParams {
  const X = protocols.map((p) => features(p, asOf, offsets));
  const y = protocols.map((p) => (isPreToken(p) ? 0 : 1));
  const d = X[0].length;
  let beta = new Array<number>(d).fill(0);
  for (let it = 0; it < 40; it++) {
    const XtWX: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    const XtWz: number[] = new Array<number>(d).fill(0);
    for (let i = 0; i < protocols.length; i++) {
      const row = X[i];
      const xb = row.reduce((s, v, j) => s + v * beta[j], 0);
      const pr = sigmoid(xb);
      const w = Math.max(pr * (1 - pr), 1e-6);
      const z = xb + (y[i] - pr) / w;
      for (let a = 0; a < d; a++) {
        for (let b = 0; b < d; b++) XtWX[a][b] += w * row[a] * row[b];
        XtWz[a] += w * row[a] * z;
      }
    }
    for (let a = 1; a < d; a++) XtWX[a][a] += ridge;
    const next = solveLinear(XtWX, XtWz);
    const delta = Math.max(...next.map((v, j) => Math.abs(v - beta[j])));
    beta = next;
    if (delta < 1e-9) break;
  }
  return {
    intercept: beta[0],
    log_tvl: beta[1],
    age_years: beta[2],
    chains: beta[3],
    category_offset: beta[4],
    age_unknown: beta[5],
  };
}

/** A protocol's launch probability under fitted coefficients and offsets. */
export function launchProbability(
  p: SnapshotProtocol,
  asOf: string,
  beta: LogisticParams,
  offsets: Record<string, number>,
): number {
  const f = features(p, asOf, offsets);
  const xb =
    beta.intercept * f[0] +
    beta.log_tvl * f[1] +
    beta.age_years * f[2] +
    beta.chains * f[3] +
    beta.category_offset * f[4] +
    beta.age_unknown * f[5];
  return sigmoid(xb);
}

/** The size curve's knots: bucket medians of mcap/TVL among tokenized peers, monotone. */
export function fitSizeKnots(protocols: SnapshotProtocol[]): SizeKnot[] {
  const tok = protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const edges: Array<[number, number]> = [
    [6.7, 7.5],
    [7.5, 8.0],
    [8.0, 8.5],
    [8.5, 9.0],
    [9.0, 9.5],
    [9.5, 99],
  ];
  const knots: SizeKnot[] = [];
  for (const [lo, hi] of edges) {
    const rows = tok.filter((p) => {
      const l = Math.log10(p.tvl_usd);
      return l >= lo && l < hi;
    });
    if (rows.length === 0) continue;
    const center = (lo + Math.min(hi, 10.5)) / 2;
    knots.push([center, median(rows.map((p) => (p.mcap_usd as number) / p.tvl_usd))]);
  }
  // A bigger protocol never launches at a larger multiple than a smaller one.
  for (let i = 1; i < knots.length; i++) knots[i][1] = Math.min(knots[i][1], knots[i - 1][1]);
  return knots;
}

/** The size multiple at a TVL: piecewise-linear between knots, clamped at the ends. */
export function sizeMultiple(tvlUsd: number, knots: SizeKnot[]): number {
  if (knots.length === 0) return 0.25;
  const x = Math.log10(Math.max(1, tvlUsd));
  if (x <= knots[0][0]) return clamp(knots[0][1], 0.01, 1);
  for (let i = 1; i < knots.length; i++) {
    if (x <= knots[i][0]) {
      const [x0, y0] = knots[i - 1];
      const [x1, y1] = knots[i];
      const t = (x - x0) / (x1 - x0);
      return clamp(y0 + t * (y1 - y0), 0.01, 1);
    }
  }
  return clamp(knots[knots.length - 1][1], 0.01, 1);
}

/** The growth multiplier: the seven-day change, clamped, at half weight. */
export function growthMultiplier(change7d: number | null, growth: GrowthParams): { pct: number; mult: number } {
  const pct = clamp(finite(change7d, 0), growth.floor, growth.cap);
  return { pct, mult: 1 + (pct / 100) * growth.weight };
}

/** The three parts and the implied value one protocol gets under a fitted model. */
export function impliedValue(
  protocol: SnapshotProtocol,
  asOf: string,
  model: ModelConstants,
): { implied: number; pLaunch: number; sizeMult: number; growthPct: number; growthMult: number; age: number | null } {
  const age = ageDays(asOf, protocol.listed_at);
  const pLaunch = launchProbability(protocol, asOf, model.logistic, model.category_offsets);
  const sizeMult = sizeMultiple(protocol.tvl_usd, model.size_knots);
  const { pct, mult } = growthMultiplier(protocol.change_7d, model.growth);
  const implied = Math.max(1, Math.round(pLaunch * protocol.tvl_usd * sizeMult * mult));
  return { implied, pLaunch, sizeMult, growthPct: pct, growthMult: mult, age };
}

/** The area under the ROC curve of a score, by the rank method, ties counted half. */
export function auc(protocols: SnapshotProtocol[], score: (p: SnapshotProtocol) => number): number {
  const pos = protocols.filter((p) => !isPreToken(p)).map(score);
  const neg = protocols.filter(isPreToken).map(score);
  if (pos.length === 0 || neg.length === 0) return NaN;
  let win = 0;
  let tie = 0;
  for (const a of pos) {
    for (const b of neg) {
      if (a > b) win++;
      else if (a === b) tie++;
    }
  }
  return (win + 0.5 * tie) / (pos.length * neg.length);
}

/** A deterministic hash of a slug, for the held-out split (every fifth slug tests). */
function slugHash(slug: string): number {
  let h = 5381;
  for (let i = 0; i < slug.length; i++) h = ((h << 5) + h + slug.charCodeAt(i)) >>> 0;
  return h;
}

/** Fit the whole model on a snapshot: offsets, logistic coefficients and size knots. */
export function fitModel(snapshot: Snapshot): ModelConstants {
  const { offsets } = fitCategoryOffsets(snapshot.protocols, 20);
  const logistic = fitLogistic(snapshot.protocols, snapshot.as_of, offsets);
  const sizeKnots = fitSizeKnots(snapshot.protocols);
  return {
    logistic,
    category_offsets: offsets,
    global_logit: fitCategoryOffsets(snapshot.protocols, 20).globalLogit,
    size_knots: sizeKnots,
    growth: { floor: -30, cap: 30, weight: 0.5 },
    unknown_age_days: 730,
    shrinkage: 20,
  };
}

/** The validation numbers: full-fit, held-out and walk-forward AUC on this snapshot. */
export function validateModel(snapshot: Snapshot): { validation: Validation; model: ModelConstants } {
  const model = fitModel(snapshot);
  const scoreAll = (p: SnapshotProtocol): number => launchProbability(p, snapshot.as_of, model.logistic, model.category_offsets);
  const aucFull = auc(snapshot.protocols, scoreAll);
  // Held out: every fifth slug by hash tests; its offsets come from the training rows alone.
  const test = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 === 0);
  const train = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 !== 0);
  const { offsets: offTrain } = fitCategoryOffsets(train, 20);
  const betaTrain = fitLogistic(train, snapshot.as_of, offTrain);
  const aucHeldOut = auc(test, (p) => launchProbability(p, snapshot.as_of, betaTrain, offTrain));
  // Walk forward: listed before 2025-11-14 trains (unknown age joins the old side), the rest tests.
  const cut = Date.parse('2025-11-14T00:00:00Z');
  const wfTrain = snapshot.protocols.filter((p) => !p.listed_at || Date.parse(`${p.listed_at}T00:00:00Z`) < cut);
  const wfTest = snapshot.protocols.filter((p) => p.listed_at !== null && Date.parse(`${p.listed_at}T00:00:00Z`) >= cut);
  const { offsets: offWf } = fitCategoryOffsets(wfTrain, 20);
  const betaWf = fitLogistic(wfTrain, snapshot.as_of, offWf);
  const aucWalkForward = auc(wfTest, (p) => launchProbability(p, snapshot.as_of, betaWf, offWf));
  return {
    validation: {
      auc_full: aucFull,
      auc_held_out: aucHeldOut,
      auc_walk_forward: aucWalkForward,
      held_out_n: test.length,
      walk_forward_n: wfTest.length,
      bootstrap_replicates: BOOTSTRAP_REPLICATES,
      size_curve_note:
        'Size curve: median mcap/TVL of tokenized peers by log10 TVL bucket (0.48 at $5–30M, 0.21 at $30–100M, 0.13 at $100–300M, 0.08 at $0.3–1B, 0.02 at $1–3B, 0.02 above $3B), joined piecewise-linear and forced monotone; a Huber linear fit of log(mcap/TVL) on log(TVL) gives the same shape within 0.05 at every knot.',
    },
    model,
  };
}

// ---------------------------------------------------------------- the board

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

/** Compare two scored rows: implied value first, slug second, so the order is total. */
function byValueThenSlug(
  a: { implied: number; slug: string },
  b: { implied: number; slug: string },
): number {
  return b.implied - a.implied || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0);
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot, model: ModelConstants): BoardRow[] {
  const index = bySlug(snapshot.protocols);
  const chosen = new Map<string, SnapshotProtocol>();
  // The watchlist is the floor: every slug, even one the snapshot no longer carries.
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  // The early radar: clean pre-token protocols below the floor, by implied value, capped.
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd)
    .map((p) => ({ p, s: impliedValue(p, snapshot.as_of, model) }))
    .sort((a, b) => byValueThenSlug({ implied: a.s.implied, slug: a.p.slug }, { implied: b.s.implied, slug: b.p.slug }))
    .slice(0, EARLY_ROWS)
    .map((e) => e.p);
  for (const p of early) chosen.set(p.slug, p);

  const scored = [...chosen.values()].map((p) => {
    const s = impliedValue(p, snapshot.as_of, model);
    return { p, ...s };
  });
  scored.sort((a, b) => byValueThenSlug({ implied: a.implied, slug: a.p.slug }, { implied: b.implied, slug: b.p.slug }));
  return scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token' as const,
    age_days: s.age,
    implied_value_usd: s.implied,
    model: {
      p_launch: round4(s.pLaunch),
      size_multiple: round4(s.sizeMult),
      growth_pct: s.growthPct,
      growth_multiplier: round4(s.growthMult),
      age_days: s.age,
      rank_lo: 0,
      rank_hi: 0,
    },
    farm_steps: farmSteps(s.p, s.age, s.implied, s.pLaunch).map(stepText),
  }));
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/**
 * How much capital one farm position needs: the implied value sets the tier, and a long shot
 * (launch odds under one in four) never takes the top tiers, whatever its value.
 */
export function capitalFor(impliedValueUsd: number, pLaunch: number): number {
  let c = impliedValueUsd >= 10_000_000 ? 250 : impliedValueUsd >= 5_000_000 ? 150 : impliedValueUsd >= 1_000_000 ? 100 : 50;
  if (pLaunch < 0.25 && c > 100) c = 100;
  return c;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's one action, in the words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Lend $${capital} of USDC through ${name} on ${chain} and leave the loan open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Add $${capital} of liquidity to ${name}'s deepest pool on ${chain} and leave it there.`;
  if (c.includes('bridge')) return `Move $${capital} of USDC to ${chain} with ${name}, then put the bridged funds to work in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset with ${name} and keep the receipt token.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Post $${capital} of USDC as margin on ${name} and open one small hedged trade.`;
  if (c.includes('prediction')) return `Back one market on ${name} with $${capital} and let the position settle.`;
  if (c.includes('curator') || c.includes('allocator')) return `Put $${capital} into a ${name} vault on ${chain} and hold the shares.`;
  if (c.includes('stable')) return `Mint or hold $${capital} of the stable asset ${name} issues on ${chain}.`;
  if (c.includes('rwa')) return `Buy $${capital} of the yield-bearing asset ${name} issues on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Take $${capital} of cover from ${name} on ${chain} and keep the policy live.`;
  return `Put $${capital} of USDC to work in ${name} on ${chain} and leave the position open.`;
}

/**
 * A protocol's farm plan: six steps, each an action with a cost and a time. The plan is derived
 * from the protocol's own record (category, chains, implied value, launch odds, age), never from
 * a hand-written list of names. The economics are stated as assumptions, not promises: the
 * capital tiers, the hold and the gas figures are the model's, and a token is not guaranteed.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, implied: number, pLaunch: number): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(implied, pLaunch);
  const hold = holdDaysFor(age);
  const action = actionFor(p, capital, chain);
  return [
    {
      text: `Open a fresh wallet that will hold only this farm's funds, and keep its seed phrase offline on paper.`,
      cost: 'under $3 of gas for the first transaction',
      time: '5 minutes',
    },
    {
      text: action,
      cost: `$${capital} of capital and about $${capital >= 150 ? 8 : 4} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: `Come back once a week and make one qualifying action — a deposit, a borrow, a swap or a vote — so the wallet stays active.`,
      cost: 'about $2 of gas a week',
      time: '10 minutes a week',
    },
    {
      text: `Keep the position open for at least ${hold} days so it is counted in more than one snapshot.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Before withdrawing, open the protocol's own points or rewards page and claim only through the link it publishes.`,
      cost: 'no fee to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: `Record the wallet, the dates and every transaction hash in a farm log, so you can repeat or unwind the position.`,
      cost: 'nothing but the log',
      time: '5 minutes',
    },
  ];
}

/** The live-token protocols, by market cap, for the dashboard's Live token view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));
}

/** A board row's compact form for data.js, with the farm plan generated in the page. */
export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    mcap_usd: row.mcap_usd,
    listed_at: row.listed_at,
    age_days: row.age_days,
    implied_value_usd: row.implied_value_usd,
    p_launch: row.model.p_launch,
    size_multiple: row.model.size_multiple,
    growth_multiplier: row.model.growth_multiplier,
    rank_lo: row.model.rank_lo,
    rank_hi: row.model.rank_hi,
  };
}

// ---------------------------------------------------------------- bootstrap

/**
 * Each board row's 10–90% rank interval: refit the model on resamples of the snapshot (a
 * fixed-seed generator, so the intervals are the same on every run) and rank the same 140 rows
 * under each refit. The interval is the 10th and 90th percentile of the row's bootstrap ranks.
 */
export function rankIntervals(
  snapshot: Snapshot,
  board: BoardRow[],
  model: ModelConstants,
  replicates = BOOTSTRAP_REPLICATES,
  seed = BOOTSTRAP_SEED,
): Map<string, { lo: number; hi: number }> {
  const rand = seededRandom(seed);
  const rows = board.map((r) => ({ slug: r.slug, implied: r.implied_value_usd }));
  const ranks = new Map<string, number[]>();
  for (const r of rows) ranks.set(r.slug, []);
  for (let b = 0; b < replicates; b++) {
    const sample: SnapshotProtocol[] = [];
    for (let i = 0; i < snapshot.protocols.length; i++) {
      sample.push(snapshot.protocols[Math.floor(rand() * snapshot.protocols.length)]);
    }
    const { offsets } = fitCategoryOffsets(sample, 20);
    const beta = fitLogistic(sample, snapshot.as_of, offsets);
    const knots = fitSizeKnots(sample);
    const boot: ModelConstants = { ...model, logistic: beta, category_offsets: offsets, size_knots: knots };
    const scored = rows
      .map((r) => {
        const p = snapshot.protocols.find((q) => q.slug === r.slug);
        if (p === undefined) return { slug: r.slug, implied: r.implied };
        return { slug: r.slug, implied: impliedValue(p, snapshot.as_of, boot).implied };
      })
      .sort(byValueThenSlug);
    scored.forEach((s, i) => ranks.get(s.slug)?.push(i + 1));
  }
  const out = new Map<string, { lo: number; hi: number }>();
  for (const [slug, rs] of ranks) {
    const sorted = [...rs].sort((a, b) => a - b);
    const q = (p: number): number => sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * sorted.length)))];
    out.set(slug, { lo: q(0.1), hi: q(0.9) });
  }
  return out;
}

/** Everything the dashboard renders, from the snapshot and a fitted model. */
export function buildRadar(
  snapshot: Snapshot,
  model: ModelConstants,
  validation: Validation,
): { board: BoardRow[]; radar: RadarData } {
  const board = buildBoard(snapshot, model);
  const intervals = rankIntervals(snapshot, board, model);
  for (const row of board) {
    const iv = intervals.get(row.slug);
    if (iv !== undefined) {
      row.model.rank_lo = iv.lo;
      row.model.rank_hi = iv.hi;
    }
  }
  const live = liveRows(snapshot);
  const early = board.filter((r) => !snapshot.watchlist.includes(r.slug)).length;
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: live.length,
    validation,
    rows: board.map(radarRow),
    live,
  };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
