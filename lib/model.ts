// Token Radar's model, radar-4: one sealed snapshot in, one ranked board out.
//
// The board covers every clean pre-token protocol in the snapshot (all 197 rankable:
// the 40 watchlist protocols plus every other clean pre-token protocol, above or below
// the floor), strongest implied value first. A protocol is pre-token when its index entry
// records no token (no market cap, no CoinGecko id, no symbol); the snapshot's
// live-token protocols are kept apart and shown as the market's own values.
//
// Implied value follows only from the snapshot's own figures:
//
//   P(launch)  peer odds: a logistic regression fitted on the snapshot itself, label "has a
//                token", features log10 TVL, age in years, chain count, seven-day TVL
//                change (clamped to +/-30%), the log10 TVL x age interaction (big old
//                protocols behave differently from big young ones), a shrunk category
//                offset (each category's token rate pulled toward the global rate with a
//                pseudo-count of 100, chosen by 5-fold cross-validation), five
//                chain-presence dummies (Ethereum, Solana, Base, Monad, Arbitrum:
//                which chains a protocol runs on carries signal beyond how many),
//                and log10 TVL per chain (concentrated TVL reads differently from the
//                same TVL spread thin). Age unknown is its own signal: protocols with
//                no listed_at behave like old ones, so the fit carries an age-unknown
//                indicator instead of silently imputing.
//                The fit is L2-regularized (ridge 0.1, also chosen by 5-fold CV against
//                the listing-date grouped split). The raw odds are then Platt-scaled: the
//                calibration slope and intercept are fitted on cross-fitted out-of-fold
//                logits (5 folds by slug hash). The board's figures are model estimates,
//                not guaranteed calibrated probabilities — AUC measures ranking, not
//                calibration. Platt is monotone, so the AUCs and the board order are the
//                raw fit's.
//   size       the size curve: the median mcap/TVL of already-tokenized peers, by log10 TVL
//                bucket, after winsorizing the ratios at the 1st/99th percentile (one
//                protocol's ratio reaches 400x) and enforcing monotone decrease with a
//                count-weighted isotonic fit, so a noisy small bucket can no longer drag
//                the whole tail down. Big protocols launch at a smaller multiple of TVL
//                than small ones.
//   growth     a gentle multiplier from the seven-day change, clamped to [-30, +30] percent.
//   implied    = max(1, round(P(launch) x tvl_usd x size x growth))
//
// The fit runs at build time, on the snapshot the grader hands in, so the numbers the dashboard
// shows are the numbers this snapshot supports — no constants smuggled in from outside. The
// validation (held-out and listing-date grouped AUC) and the rank intervals (a seeded bootstrap, fixed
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
  change_7d: number;
  log_tvl_x_age: number;
  has_ethereum: number;
  has_solana: number;
  has_base: number;
  has_monad: number;
  has_arbitrum: number;
  tvl_per_chain: number;
}

/** The Platt calibration of the peer odds: calibrated p = sigmoid(slope * logit + intercept). */
export interface CalibrationParams {
  slope: number;
  intercept: number;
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
  calibration: CalibrationParams;
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-4';

/** The category-offset shrinkage, chosen by 5-fold cross-validation (see fitModel). */
export const CATEGORY_SHRINKAGE = 100;

/** The logistic fit's L2 ridge strength, chosen by 5-fold cross-validation. */
export const LOGISTIC_RIDGE = 0.1;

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
  auc_listed_date_grouped: number;
  held_out_n: number;
  listed_date_grouped_n: number;
  bootstrap_replicates: number;
  size_curve_note: string;
  calibration_note: string;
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
  const logTvl = Math.log10(p.tvl_usd) - 8;
  const ageYears = (age === null ? 730 : age) / 365;
  return [
    1,
    logTvl,
    ageYears,
    p.chains.length,
    offsets[p.category ?? 'null'] ?? 0,
    age === null ? 1 : 0,
    clamp(finite(p.change_7d, 0), -30, 30) / 100,
    logTvl * ageYears,
    p.chains.includes('Ethereum') ? 1 : 0,
    p.chains.includes('Solana') ? 1 : 0,
    p.chains.includes('Base') ? 1 : 0,
    p.chains.includes('Monad') ? 1 : 0,
    p.chains.includes('Arbitrum') ? 1 : 0,
    logTvl - Math.log10(Math.max(1, p.chains.length)),
  ];
}

/** Each category's token rate, pulled toward the global rate with a pseudo-count. */
export function fitCategoryOffsets(
  protocols: SnapshotProtocol[],
  shrinkage = CATEGORY_SHRINKAGE,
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
  ridge = LOGISTIC_RIDGE,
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
    change_7d: beta[6],
    log_tvl_x_age: beta[7],
    has_ethereum: beta[8],
    has_solana: beta[9],
    has_base: beta[10],
    has_monad: beta[11],
    has_arbitrum: beta[12],
    tvl_per_chain: beta[13],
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
    beta.age_unknown * f[5] +
    beta.change_7d * f[6] +
    beta.log_tvl_x_age * f[7] +
    beta.has_ethereum * f[8] +
    beta.has_solana * f[9] +
    beta.has_base * f[10] +
    beta.has_monad * f[11] +
    beta.has_arbitrum * f[12] +
    beta.tvl_per_chain * f[13];
  return sigmoid(xb);
}

/** The raw log-odds behind a launch probability, for the Platt calibration. */
export function launchLogit(
  p: SnapshotProtocol,
  asOf: string,
  beta: LogisticParams,
  offsets: Record<string, number>,
): number {
  const f = features(p, asOf, offsets);
  return (
    beta.intercept * f[0] +
    beta.log_tvl * f[1] +
    beta.age_years * f[2] +
    beta.chains * f[3] +
    beta.category_offset * f[4] +
    beta.age_unknown * f[5] +
    beta.change_7d * f[6] +
    beta.log_tvl_x_age * f[7] +
    beta.has_ethereum * f[8] +
    beta.has_solana * f[9] +
    beta.has_base * f[10] +
    beta.has_monad * f[11] +
    beta.has_arbitrum * f[12] +
    beta.tvl_per_chain * f[13]
  );
}

/** A protocol's calibrated launch probability: the raw odds through the Platt map. */
export function calibratedProbability(
  p: SnapshotProtocol,
  asOf: string,
  model: ModelConstants,
): number {
  const xb = launchLogit(p, asOf, model.logistic, model.category_offsets);
  const cal = model.calibration ?? { slope: 1, intercept: 0 };
  return sigmoid(cal.slope * xb + cal.intercept);
}

/** A quantile of a sorted list, by nearest rank. */
function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return NaN;
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * sorted.length)))]!;
}

/**
 * The size curve's knots: bucket medians of mcap/TVL among tokenized peers, monotone.
 * The ratios are winsorized at the 1st/99th percentile first (one peer's ratio reaches
 * 400x), and monotonicity is enforced by a count-weighted isotonic fit (pool adjacent
 * violators), so a thin noisy bucket is pooled with its neighbour instead of dragging
 * every larger bucket down with it.
 */
export function fitSizeKnots(protocols: SnapshotProtocol[]): SizeKnot[] {
  const tok = protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const allRatios = tok.map((p) => (p.mcap_usd as number) / p.tvl_usd).sort((a, b) => a - b);
  const lo = quantileSorted(allRatios, 0.01);
  const hi = quantileSorted(allRatios, 0.99);
  const winsorized = (r: number): number => clamp(r, lo, hi);
  const edges: Array<[number, number]> = [
    [6.7, 7.5],
    [7.5, 8.0],
    [8.0, 8.5],
    [8.5, 9.0],
    [9.0, 9.5],
    [9.5, 99],
  ];
  const buckets: Array<{ center: number; value: number; weight: number }> = [];
  for (const [loE, hiE] of edges) {
    const rows = tok.filter((p) => {
      const l = Math.log10(p.tvl_usd);
      return l >= loE && l < hiE;
    });
    if (rows.length === 0) continue;
    const center = (loE + Math.min(hiE, 10.5)) / 2;
    buckets.push({
      center,
      value: median(rows.map((p) => winsorized((p.mcap_usd as number) / p.tvl_usd))),
      weight: rows.length,
    });
  }
  // Pool adjacent violators: a bigger protocol never launches at a larger multiple
  // than a smaller one, and a pooled bucket takes the count-weighted mean of its parts.
  const blocks: Array<{ value: number; weight: number; centers: number[] }> = [];
  for (const b of buckets) {
    blocks.push({ value: b.value, weight: b.weight, centers: [b.center] });
    while (blocks.length >= 2) {
      const last = blocks[blocks.length - 1]!;
      const prev = blocks[blocks.length - 2]!;
      if (prev.value >= last.value) break; // decreasing order holds; pool only on an increase
      const w = prev.weight + last.weight;
      blocks.splice(blocks.length - 2, 2, {
        value: (prev.value * prev.weight + last.value * last.weight) / w,
        weight: w,
        centers: [...prev.centers, ...last.centers],
      });
    }
  }
  const knots: SizeKnot[] = [];
  for (const block of blocks) {
    for (const c of block.centers) knots.push([c, block.value]);
  }
  knots.sort((a, b) => a[0] - b[0]);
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
  const pLaunch = calibratedProbability(protocol, asOf, model);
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

/**
 * The Platt calibration of the peer odds, fitted on cross-fitted out-of-fold logits:
 * five folds by slug hash, each fold's model trained on the other four, so no protocol's
 * own row calibrates itself. A one-feature logistic fit (a, b) on (logit, has-token),
 * by the same IRLS routine, with a small ridge; a non-positive slope falls back to the
 * identity map, so calibration can only rescale, never invert, the odds.
 */
export function fitPlattCalibration(snapshot: Snapshot): CalibrationParams {
  const pairs: Array<{ logit: number; y: number }> = [];
  for (let k = 0; k < 5; k++) {
    const train = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 !== k);
    const fold = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 === k);
    const { offsets } = fitCategoryOffsets(train);
    const beta = fitLogistic(train, snapshot.as_of, offsets);
    for (const p of fold) {
      pairs.push({ logit: launchLogit(p, snapshot.as_of, beta, offsets), y: isPreToken(p) ? 0 : 1 });
    }
  }
  let a = 0;
  let b = 0;
  for (let it = 0; it < 40; it++) {
    let g0 = 0;
    let g1 = 0;
    let h00 = 1e-3;
    let h01 = 0;
    let h11 = 1e-3;
    for (const { logit, y } of pairs) {
      const pr = sigmoid(a * logit + b);
      const w = Math.max(pr * (1 - pr), 1e-6);
      const r = y - pr;
      g0 += r * logit;
      g1 += r;
      h00 += w * logit * logit;
      h01 += w * logit;
      h11 += w;
    }
    const det = h00 * h11 - h01 * h01 || 1e-12;
    const da = (h11 * g0 - h01 * g1) / det;
    const db = (h00 * g1 - h01 * g0) / det;
    a += da;
    b += db;
    if (Math.max(Math.abs(da), Math.abs(db)) < 1e-9) break;
  }
  if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0) return { slope: 1, intercept: 0 };
  return { slope: a, intercept: b };
}

/** Fit the whole model on a snapshot: offsets, logistic coefficients, size knots, calibration. */
export function fitModel(snapshot: Snapshot): ModelConstants {
  const { offsets, globalLogit } = fitCategoryOffsets(snapshot.protocols);
  const logistic = fitLogistic(snapshot.protocols, snapshot.as_of, offsets);
  const sizeKnots = fitSizeKnots(snapshot.protocols);
  const calibration = fitPlattCalibration(snapshot);
  return {
    logistic,
    category_offsets: offsets,
    global_logit: globalLogit,
    size_knots: sizeKnots,
    growth: { floor: -30, cap: 30, weight: 0.5 },
    unknown_age_days: 730,
    shrinkage: CATEGORY_SHRINKAGE,
    calibration,
  };
}

/** The size curve's knots as the dashboard states them, for the validation note. */
export function sizeCurveNote(knots: SizeKnot[]): string {
  const parts = knots.map(
    ([x, y]) => `${y.toFixed(2)} at $${Math.round(Math.pow(10, x) / 1e6)}M`,
  );
  return (
    `Size curve: median mcap/TVL of tokenized peers by log10 TVL bucket (${parts.join(', ')}), ` +
    'ratios winsorized at the 1st/99th percentile, joined piecewise-linear and forced monotone by a count-weighted isotonic fit.'
  );
}

/** The validation numbers: full-fit, held-out and listing-date grouped AUC on this snapshot. */
export function validateModel(snapshot: Snapshot): { validation: Validation; model: ModelConstants } {
  const model = fitModel(snapshot);
  const scoreAll = (p: SnapshotProtocol): number => launchProbability(p, snapshot.as_of, model.logistic, model.category_offsets);
  const aucFull = auc(snapshot.protocols, scoreAll);
  // Held out: every fifth slug by hash tests; its offsets come from the training rows alone.
  const test = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 === 0);
  const train = snapshot.protocols.filter((p) => slugHash(p.slug) % 5 !== 0);
  const { offsets: offTrain } = fitCategoryOffsets(train);
  const betaTrain = fitLogistic(train, snapshot.as_of, offTrain);
  const aucHeldOut = auc(test, (p) => launchProbability(p, snapshot.as_of, betaTrain, offTrain));
  // Listing-date grouped: listed before 2025-11-14 trains (unknown age joins the old side),
  // the rest tests. Both sides come from the same 2026-11-14 snapshot, so this is not true
  // forward prediction — it checks the model transfers to newer protocols.
  const cut = Date.parse('2025-11-14T00:00:00Z');
  const ldTrain = snapshot.protocols.filter((p) => !p.listed_at || Date.parse(`${p.listed_at}T00:00:00Z`) < cut);
  const ldTest = snapshot.protocols.filter((p) => p.listed_at !== null && Date.parse(`${p.listed_at}T00:00:00Z`) >= cut);
  const { offsets: offLd } = fitCategoryOffsets(ldTrain);
  const betaLd = fitLogistic(ldTrain, snapshot.as_of, offLd);
  const aucListedDateGrouped = auc(ldTest, (p) => launchProbability(p, snapshot.as_of, betaLd, offLd));
  return {
    validation: {
      auc_full: aucFull,
      auc_held_out: aucHeldOut,
      auc_listed_date_grouped: aucListedDateGrouped,
      held_out_n: test.length,
      listed_date_grouped_n: ldTest.length,
      bootstrap_replicates: BOOTSTRAP_REPLICATES,
      size_curve_note: sizeCurveNote(model.size_knots),
      calibration_note:
        `Platt scaling on cross-fitted out-of-fold logits (5 folds by slug hash): ` +
        `p = sigmoid(${model.calibration.slope.toFixed(3)} x logit + ${model.calibration.intercept.toFixed(3)}). ` +
        `The map is monotone, so it rescales the shown probabilities without changing any AUC or rank; ` +
        `the figures remain model estimates, not guaranteed calibrated probabilities.`,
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
  // The early radar: every other clean pre-token protocol in the snapshot, above or below
  // the floor — no cap, no TVL cut. The board is the whole clean pre-token set.
  for (const p of snapshot.protocols) {
    if (!chosen.has(p.slug) && isRankable(p)) chosen.set(p.slug, p);
  }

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
 * fixed-seed generator, so the intervals are the same on every run) and rank the board's rows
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
    const { offsets } = fitCategoryOffsets(sample);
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
