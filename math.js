/* parzen-lab - all the math, dependency-free.
   Shared by the UI thread (truth curves) and the worker (Parzen jobs + training).

   Registries make this extensible without touching the UI:
   - DISTRIBUTIONS: mixture component families
   - KERNELS: Parzen window shapes
   - STRATEGIES: window-size selectors                                          */

"use strict";

export const CV_MAX_N = 2000;   // CV selectors are O(n^2 * candidates)
export const GRID_POINTS = 301;

/* ---------------------------------------------------------------- seeded RNG */

export function makeRng(seed) {
  // mulberry32: tiny, fast, good enough for teaching; deterministic per seed
  let a = seed >>> 0;
  const rng = () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  rng.normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u, v, s;
    do { u = 2 * rng() - 1; v = 2 * rng() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const m = Math.sqrt(-2 * Math.log(s) / s);
    spare = v * m;
    return u * m;
  };
  return rng;
}

/* ---------------------------------------------------------------- special functions */

export function erf(x) {
  // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
  const s = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}

const gaussCdf = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
const gaussPdf = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

const LANCZOS = [76.18009172947146, -86.50532032941677, 24.01409824083091,
  -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];

export function lgamma(x) {
  let y = x;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += LANCZOS[j] / ++y;
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

function betacf(a, b, x) {
  const EPS = 3e-12, FPMIN = 1e-300;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 200; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

export function ibeta(a, b, x) {
  // regularized incomplete beta I_x(a, b)
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? bt * betacf(a, b, x) / a : 1 - bt * betacf(b, a, 1 - x) / b;
}

function gammaSample(shape, rng) {
  // Marsaglia & Tsang (2000)
  if (shape < 1) return gammaSample(shape + 1, rng) * Math.pow(rng(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do { x = rng.normal(); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/* ---------------------------------------------------------------- distribution components */

function pos(v, name) {
  if (!(v > 0)) throw new Error(`${name} must be positive`);
  return v;
}

export const DISTRIBUTIONS = {
  gaussian: {
    params: { mean: 0, std: 1 },
    make: (p) => {
      const s = pos(p.std, "std");
      return {
        pdf: (x) => gaussPdf((x - p.mean) / s) / s,
        cdf: (x) => gaussCdf((x - p.mean) / s),
        sample: (rng) => p.mean + s * rng.normal(),
      };
    },
  },
  uniform: {
    params: { low: -1, high: 1 },
    make: (p) => {
      const w = pos(p.high - p.low, "high - low");
      return {
        pdf: (x) => (x >= p.low && x <= p.high ? 1 / w : 0),
        cdf: (x) => Math.min(Math.max((x - p.low) / w, 0), 1),
        sample: (rng) => p.low + w * rng(),
      };
    },
  },
  exponential: {
    params: { shift: 0, rate: 1 },
    make: (p) => {
      const r = pos(p.rate, "rate");
      return {
        pdf: (x) => (x >= p.shift ? r * Math.exp(-r * (x - p.shift)) : 0),
        cdf: (x) => (x >= p.shift ? 1 - Math.exp(-r * (x - p.shift)) : 0),
        sample: (rng) => p.shift - Math.log(1 - rng()) / r,
      };
    },
  },
  laplace: {
    params: { mean: 0, scale: 1 },
    make: (p) => {
      const b = pos(p.scale, "scale");
      return {
        pdf: (x) => Math.exp(-Math.abs(x - p.mean) / b) / (2 * b),
        cdf: (x) => (x < p.mean ? 0.5 * Math.exp((x - p.mean) / b) : 1 - 0.5 * Math.exp(-(x - p.mean) / b)),
        sample: (rng) => {
          const w = rng() - 0.5;
          return p.mean - b * Math.sign(w) * Math.log(1 - 2 * Math.abs(w));
        },
      };
    },
  },
  student_t: {
    params: { df: 3, loc: 0, scale: 1 },
    make: (p) => {
      const df = pos(p.df, "df"), s = pos(p.scale, "scale");
      const logNorm = lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI);
      return {
        pdf: (x) => {
          const t = (x - p.loc) / s;
          return Math.exp(logNorm - ((df + 1) / 2) * Math.log(1 + t * t / df)) / s;
        },
        cdf: (x) => {
          const t = (x - p.loc) / s;
          const w = ibeta(df / 2, 0.5, df / (df + t * t)) / 2;
          return t > 0 ? 1 - w : w;
        },
        sample: (rng) => {
          const chi2 = 2 * gammaSample(df / 2, rng);
          return p.loc + s * rng.normal() / Math.sqrt(chi2 / df);
        },
      };
    },
  },
};

function ppfNumeric(cdf, q) {
  let lo = -1, hi = 1;
  for (let i = 0; i < 80 && cdf(lo) > q; i++) lo *= 2;
  for (let i = 0; i < 80 && cdf(hi) < q; i++) hi *= 2;
  for (let i = 0; i < 90; i++) {
    const mid = (lo + hi) / 2;
    if (cdf(mid) < q) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

export function makeMixture(components) {
  if (!components?.length) throw new Error("add at least one component");
  const dists = components.map((c) => {
    const fam = DISTRIBUTIONS[c.type];
    if (!fam) throw new Error(`unknown component type "${c.type}"`);
    return fam.make({ ...fam.params, ...c.params });
  });
  let weights = components.map((c) => Number(c.weight ?? 1));
  const tot = weights.reduce((a, b) => a + b, 0);
  if (weights.some((w) => w < 0) || tot <= 0) throw new Error("weights must be non-negative and not all zero");
  weights = weights.map((w) => w / tot);

  const pdf = (x) => dists.reduce((a, d, i) => a + weights[i] * d.pdf(x), 0);
  const cdf = (x) => dists.reduce((a, d, i) => a + weights[i] * d.cdf(x), 0);
  const sample = (n, rng) => {
    const out = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let u = rng(), k = 0;
      while (k < weights.length - 1 && u > weights[k]) { u -= weights[k]; k++; }
      out[j] = dists[k].sample(rng);
    }
    return out;
  };
  const grid = (m = GRID_POINTS) => {
    const lo = Math.min(...dists.map((d) => ppfNumeric(d.cdf, 0.001)));
    const hi = Math.max(...dists.map((d) => ppfNumeric(d.cdf, 0.999)));
    const pad = 0.08 * (hi - lo);
    const g = new Float64Array(m);
    for (let i = 0; i < m; i++) g[i] = lo - pad + ((hi - lo + 2 * pad) * i) / (m - 1);
    return g;
  };
  return { pdf, cdf, sample, grid };
}

/* ---------------------------------------------------------------- Parzen windows */

export const KERNELS = {
  logistic: {
    cdf: (u) => 1 / (1 + Math.exp(-u)),
    pdf: (u) => { const s = 1 / (1 + Math.exp(-u)); return s * (1 - s); },
    std: Math.PI / Math.sqrt(3),
  },
  gaussian: { cdf: gaussCdf, pdf: gaussPdf, std: 1 },
  box: {
    cdf: (u) => Math.min(Math.max((u + 1) / 2, 0), 1),
    pdf: (u) => (Math.abs(u) <= 1 ? 0.5 : 0),
    std: 1 / Math.sqrt(3),
  },
  epanechnikov: {
    cdf: (u) => { const t = Math.min(Math.max(u, -1), 1); return 0.5 + 0.75 * t - 0.25 * t * t * t; },
    pdf: (u) => (Math.abs(u) <= 1 ? 0.75 * (1 - u * u) : 0),
    std: 1 / Math.sqrt(5),
  },
  triangular: {
    cdf: (u) => { const t = Math.min(Math.max(u, -1), 1); return t < 0 ? 0.5 * (t + 1) * (t + 1) : 1 - 0.5 * (1 - t) * (1 - t); },
    pdf: (u) => Math.max(1 - Math.abs(u), 0),
    std: 1 / Math.sqrt(6),
  },
};

/** Parzen estimate at points x; h is a number or a per-sample array. */
export function parzenEval(x, samples, h, kernelName, which) {
  const k = KERNELS[kernelName];
  if (!k) throw new Error(`unknown window shape "${kernelName}"`);
  const fn = which === "pdf" ? k.pdf : k.cdf;
  const perSample = typeof h !== "number";
  const n = samples.length;
  const out = new Float64Array(x.length);
  for (let g = 0; g < x.length; g++) {
    let acc = 0;
    const xg = x[g];
    for (let i = 0; i < n; i++) {
      const hi = perSample ? h[i] : h;
      const v = fn((xg - samples[i]) / hi);
      acc += which === "pdf" ? v / hi : v;
    }
    out[g] = acc / n;
  }
  return out;
}

export const parzenCdf = (x, s, h, k) => parzenEval(x, s, h, k, "cdf");
export const parzenPdf = (x, s, h, k) => parzenEval(x, s, h, k, "pdf");

/* ---------------------------------------------------------------- window-size selectors */

function sampleStd(a) {
  const n = a.length;
  let m = 0;
  for (const v of a) m += v;
  m /= n;
  let s = 0;
  for (const v of a) s += (v - m) * (v - m);
  return Math.sqrt(s / (n - 1));
}

function percentile(sorted, q) {
  const idx = q * (sorted.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function silverman(samples) {
  const n = samples.length;
  if (n < 2) throw new Error("need at least 2 samples");
  const sorted = Float64Array.from(samples).sort();
  const iqr = percentile(sorted, 0.75) - percentile(sorted, 0.25);
  const std = sampleStd(samples);
  const spread = iqr > 0 ? Math.min(std, iqr / 1.349) : std;
  if (!(spread > 0)) throw new Error("samples have zero spread");
  return 0.9 * spread * Math.pow(n, -0.2);
}

export const varianceMatched = (samples, kernel) => silverman(samples) / KERNELS[kernel].std;

function candidates(samples, nGrid = 40, lo = 0.1, hi = 2.0) {
  const h0 = silverman(samples);
  const out = [];
  for (let i = 0; i < nGrid; i++) out.push(h0 * lo * Math.pow(hi / lo, i / (nGrid - 1)));
  return out;
}

function looDensity(samples, h, kernel) {
  // leave-one-out density at each sample (excludes its own window)
  const k = KERNELS[kernel].pdf;
  const n = samples.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let j = 0; j < n; j++) {
      if (j !== i) acc += k((samples[i] - samples[j]) / h);
    }
    out[i] = acc / ((n - 1) * h);
  }
  return out;
}

export function likelihoodCv(samples, kernel) {
  let bestH = 0, bestScore = -Infinity;
  for (const h of candidates(samples)) {
    const f = looDensity(samples, h, kernel);
    let score = 0;
    for (const v of f) score += Math.log(Math.max(v, 1e-300));
    if (score > bestScore) { bestScore = score; bestH = h; }
  }
  return bestH;
}

export function lscv(samples, kernel) {
  const h0 = silverman(samples);
  let mn = Infinity, mx = -Infinity;
  for (const v of samples) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const G = 2000;
  const grid = new Float64Array(G);
  for (let i = 0; i < G; i++) grid[i] = mn - 5 * h0 + ((mx - mn + 10 * h0) * i) / (G - 1);
  const dg = grid[1] - grid[0];
  let bestH = 0, bestScore = Infinity;
  for (const h of candidates(samples)) {
    const f = parzenPdf(grid, samples, h, kernel);
    let term1 = 0;
    for (let i = 0; i < G; i++) term1 += f[i] * f[i] * (i === 0 || i === G - 1 ? 0.5 : 1);
    term1 *= dg;
    const loo = looDensity(samples, h, kernel);
    let term2 = 0;
    for (const v of loo) term2 += v;
    const score = term1 - (2 * term2) / samples.length;
    if (score < bestScore) { bestScore = score; bestH = h; }
  }
  return bestH;
}

export function adaptive(samples, kernel) {
  // Abramson: h_i = pilot * (f_pilot(x_i) / g)^(-1/2), g = geometric mean
  const pilot = varianceMatched(samples, kernel);
  const f = parzenPdf(samples, samples, pilot, kernel);
  let logG = 0;
  for (const v of f) logG += Math.log(Math.max(v, 1e-300));
  const g = Math.exp(logG / f.length);
  const out = new Float64Array(samples.length);
  for (let i = 0; i < out.length; i++) out[i] = pilot * Math.pow(Math.max(f[i], 1e-300) / g, -0.5);
  return out;
}

/* Every strategy receives (samples, kernel, cfg); cfg carries strategy-specific inputs
   (cfg.h1 for the fixed schedule, cfg.h_manual for the manual slider). */
export const STRATEGIES = {
  sqrt_n: (s, k, cfg) => {
    // the course's fixed (deterministic) schedule: pick h1 once, shrink as h1/sqrt(n)
    const h1 = Number(cfg?.h1 ?? 1);
    if (!(h1 > 0)) throw new Error("the h1/sqrt(n) rule needs a positive h1");
    return h1 / Math.sqrt(s.length);
  },
  manual: (s, k, cfg) => {
    const h = cfg?.h_manual;
    if (!(h > 0)) throw new Error("manual strategy needs a positive window size");
    return h;
  },
  silverman: (s) => silverman(s),
  variance_matched: (s, k) => varianceMatched(s, k),
  adaptive: (s, k) => adaptive(s, k),
  likelihood_cv: (s, k) => likelihoodCv(s, k),
  lscv: (s, k) => lscv(s, k),
};

export function empiricalCdfOnGrid(samples, grid) {
  const sorted = Float64Array.from(samples).sort();
  const out = new Float64Array(grid.length);
  for (let g = 0; g < grid.length; g++) {
    let lo = 0, hi = sorted.length;   // count of samples <= grid[g]
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] <= grid[g]) lo = mid + 1; else hi = mid;
    }
    out[g] = lo / sorted.length;
  }
  return out;
}

/* ---------------------------------------------------------------- small numerics for eval */

export function numericGradient(y, x) {
  const n = y.length;
  const out = new Float64Array(n);
  out[0] = (y[1] - y[0]) / (x[1] - x[0]);
  out[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
  for (let i = 1; i < n - 1; i++) out[i] = (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1]);
  return out;
}

export function trapezoid(y, x) {
  let acc = 0;
  for (let i = 1; i < y.length; i++) acc += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
  return acc;
}

export function ksDistance(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

export function rectifyCdf(cdf, grid) {
  // cumulative max + rescale to [0,1]; pdf = clamped numeric gradient (mass -> 1)
  const rc = Float64Array.from(cdf);
  for (let i = 1; i < rc.length; i++) rc[i] = Math.max(rc[i], rc[i - 1]);
  const lo = rc[0], hi = rc[rc.length - 1];
  if (hi > lo) for (let i = 0; i < rc.length; i++) rc[i] = (rc[i] - lo) / (hi - lo);
  const pdf = numericGradient(rc, grid).map((v) => Math.max(v, 0));
  return [rc, pdf];
}
