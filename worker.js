/* parzen-lab - web worker: Parzen estimation jobs and the MLP training engine.
   Speaks the same message protocol as the original FastAPI/websocket backend:
   hello / snapshot / done / status / saved / error frames, plus
   start / continue / pause / resume / stop / prune / unprune / save commands.

   The MLP is a hand-rolled dense network (forward + backprop + Adam/SGD).
   The monotonicity and curvature penalties use finite differences on the
   collocation points, so plain backprop covers them (no higher-order autodiff). */

"use strict";

import {
  CV_MAX_N, KERNELS, STRATEGIES, makeMixture, makeRng,
  parzenCdf, parzenPdf, empiricalCdfOnGrid,
  numericGradient, trapezoid, ksDistance, rectifyCdf,
} from "./math.js";

/* ================================================================ parzen job */

function parzenPayload(cfg) {
  const mix = makeMixture(cfg.components);
  const n = Math.round(cfg.n ?? 1000);
  if (!(n >= 10 && n <= 50000)) throw new Error("sample count must be between 10 and 50000");
  const kernel = cfg.kernel ?? "logistic";
  if (!KERNELS[kernel]) throw new Error(`unknown window shape "${kernel}"`);
  const strategy = STRATEGIES[cfg.strategy ?? "silverman"];
  if (!strategy) throw new Error(`unknown strategy "${cfg.strategy}"`);
  if ((cfg.strategy === "lscv" || cfg.strategy === "likelihood_cv") && n > CV_MAX_N) {
    throw new Error(`cross-validation is O(n²) and capped at n = ${CV_MAX_N}; use variance-matched (or fewer samples)`);
  }
  const rng = makeRng(cfg.seed ?? 0);
  const samples = mix.sample(n, rng);
  const h = strategy(samples, kernel, cfg);
  const grid = mix.grid();
  const pCdf = parzenCdf(grid, samples, h, kernel);
  const pPdf = parzenPdf(grid, samples, h, kernel);
  const tCdf = Float64Array.from(grid, mix.cdf);
  const tPdf = Float64Array.from(grid, mix.pdf);
  const perSample = typeof h !== "number";
  const hArr = perSample ? h : [h];
  let hMin = Infinity, hMax = -Infinity, hSum = 0;
  for (const v of hArr) { hMin = Math.min(hMin, v); hMax = Math.max(hMax, v); hSum += v; }
  return {
    samples: [...samples],
    h: perSample ? [...h] : h,
    h_summary: { mean: hSum / hArr.length, min: hMin, max: hMax, per_sample: perSample },
    grid: [...grid],
    parzen_pdf: [...pPdf], parzen_cdf: [...pCdf],
    truth_pdf: [...tPdf], truth_cdf: [...tCdf],
    ks_vs_truth: ksDistance(pCdf, tCdf),
    empirical_cdf: [...empiricalCdfOnGrid(samples, grid)],
  };
}

/* ================================================================ the MLP */

// needsZ: whether the derivative needs the pre-activation (sigmoid/tanh recover it from a,
// so their Z buffers are never stored at all)
const ACTIVATIONS = {
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), df: (z, a) => a * (1 - a), monotone: true, needsZ: false },
  tanh: { f: Math.tanh, df: (z, a) => 1 - a * a, monotone: true, needsZ: false },
  softplus: { f: (z) => (z > 30 ? z : Math.log1p(Math.exp(z))), df: (z) => 1 / (1 + Math.exp(-z)), monotone: true, needsZ: true },
  silu: { f: (z) => z / (1 + Math.exp(-z)), df: (z) => { const s = 1 / (1 + Math.exp(-z)); return s + z * s * (1 - s); }, monotone: false, needsZ: true },
};

const softplus = ACTIVATIONS.softplus.f;
const sigmoid = ACTIVATIONS.sigmoid.f;

class MLP {
  /** sizes = [1, h1, ..., 1]; final activation is always a sigmoid (CDF range). */
  constructor(sizes, activation, monotone, seed) {
    if (monotone && !ACTIVATIONS[activation].monotone) {
      throw new Error(`activation "${activation}" is not monotone; cannot use with the Sill constraint`);
    }
    this.sizes = sizes;
    this.act = ACTIVATIONS[activation];
    this.monotone = monotone;
    this._bufs = new Map();   // per-batch-size reusable forward/backward buffers (GC relief)
    this._eff = null;         // cached effective (softplus) weights in monotone mode
    const rng = makeRng(seed);
    this.W = []; this.b = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const fi = sizes[l], fo = sizes[l + 1];
      const limit = Math.sqrt(6 / (fi + fo));
      const w = new Float64Array(fo * fi);
      for (let i = 0; i < w.length; i++) {
        if (monotone) {
          // start softplus(raw) at a modest positive Xavier-like scale (inverse softplus)
          const eff = Math.max(rng() * limit, 1e-6);
          w[i] = Math.log(Math.expm1(eff));
        } else {
          w[i] = (2 * rng() - 1) * limit;
        }
      }
      this.W.push(w);
      this.b.push(new Float64Array(fo));
    }
  }

  markDirty() { this._eff = null; }

  effW(l) {
    if (!this.monotone) return this.W[l];
    if (!this._eff) {
      this._eff = this.W.map((raw) => {
        const out = new Float64Array(raw.length);
        for (let i = 0; i < raw.length; i++) out[i] = softplus(raw[i]);
        return out;
      });
    }
    return this._eff[l];
  }

  _buffers(B) {
    let buf = this._bufs.get(B);
    if (!buf) {
      buf = {
        A: this.sizes.map((s) => new Float64Array(B * s)),
        Z: this.act.needsZ ? this.sizes.slice(1).map((s) => new Float64Array(B * s)) : null,
        D: this.sizes.map((s) => new Float64Array(B * s)),
      };
      this._bufs.set(B, buf);
    }
    return buf;
  }

  /** batch forward into reused buffers; caches activations for backprop when train=true */
  forward(x, train = false) {
    const L = this.W.length;
    const B = x.length;
    const buf = this._buffers(B);
    buf.A[0].set(x);
    let cur = buf.A[0];
    for (let l = 0; l < L; l++) {
      const fi = this.sizes[l], fo = this.sizes[l + 1];
      const w = this.effW(l), bias = this.b[l];
      const a = buf.A[l + 1];
      const isLast = l === L - 1;
      const f = isLast ? sigmoid : this.act.f;
      const z = !isLast && this.act.needsZ ? buf.Z[l] : null;
      for (let bIdx = 0; bIdx < B; bIdx++) {
        const rowIn = bIdx * fi;
        for (let o = 0; o < fo; o++) {
          let acc = bias[o];
          const wRow = o * fi;
          for (let i = 0; i < fi; i++) acc += w[wRow + i] * cur[rowIn + i];
          const idx = bIdx * fo + o;
          if (z) z[idx] = acc;
          a[idx] = f(acc);
        }
      }
      cur = a;
    }
    return train ? { out: cur, A: buf.A, Z: buf.Z, D: buf.D } : cur;
  }

  /** backprop dLoss/dOut into parameter gradients (accumulated into gW/gb) */
  backward(cache, dOut, gW, gb) {
    const L = this.W.length;
    const B = dOut.length;
    const lastA = cache.A[L];
    const delta0 = cache.D[L];
    for (let i = 0; i < B; i++) delta0[i] = dOut[i] * lastA[i] * (1 - lastA[i]);   // final sigmoid
    let delta = delta0;
    for (let l = L - 1; l >= 0; l--) {
      const fi = this.sizes[l], fo = this.sizes[l + 1];
      const aPrev = cache.A[l];
      const w = this.effW(l);
      const gWl = gW[l], gbl = gb[l];
      for (let bIdx = 0; bIdx < B; bIdx++) {
        for (let o = 0; o < fo; o++) {
          const d = delta[bIdx * fo + o];
          if (d === 0) continue;
          gbl[o] += d;
          const wRow = o * fi, rowIn = bIdx * fi;
          for (let i = 0; i < fi; i++) gWl[wRow + i] += d * aPrev[rowIn + i];
        }
      }
      if (l > 0) {
        const zPrev = cache.Z ? cache.Z[l - 1] : null;
        const aAct = cache.A[l];
        const next = cache.D[l];
        const df = this.act.df;
        for (let bIdx = 0; bIdx < B; bIdx++) {
          for (let i = 0; i < fi; i++) {
            let acc = 0;
            for (let o = 0; o < fo; o++) acc += w[o * fi + i] * delta[bIdx * fo + o];
            const idx = bIdx * fi + i;
            next[idx] = acc * df(zPrev ? zPrev[idx] : 0, aAct[idx]);
          }
        }
        delta = next;
      }
    }
  }

  /** Sill chain rule, applied ONCE per step after all backward passes: dRaw = dEff * sigmoid(raw) */
  chainMonotone(gW) {
    if (!this.monotone) return;
    for (let l = 0; l < this.W.length; l++) {
      const raw = this.W[l];
      for (let i = 0; i < raw.length; i++) gW[l][i] *= sigmoid(raw[i]);
    }
  }

  scratch(B) {
    if (!this._scratch) this._scratch = new Map();
    let s = this._scratch.get(B);
    if (!s) { s = new Float64Array(B); this._scratch.set(B, s); }
    return s;
  }
}

/* ================================================================ data-parallel gradient

   The full-batch data gradient is ALWAYS computed as 4 fixed shards reduced in fixed order,
   whether the shards run on sub-workers (parallel) or in a loop (fallback). Fixed shards and
   a fixed reduction order make the floating-point result identical everywhere: same numbers
   on any machine, any core count, parallel or not. Parallelism only changes wall-clock time. */

const SHARDS = 4;
const PARALLEL_MIN_N = 4000;   // below this, message round-trips cost more than they save
let shardPool = null;          // sub-workers, spawned once, reused across runs
let shardSeq = 0;
const shardWaits = new Map();  // seq -> resolve

/** partial data gradient of one shard; returns the (unnormalized) sum of squared errors */
function shardGradLocal(model, inputs, targets, nTotal, gW, gb) {
  const B = inputs.length;
  const cache = model.forward(inputs, true);
  const dOut = model.scratch(B);
  let lossSum = 0;
  for (let i = 0; i < B; i++) {
    const diff = cache.out[i] - targets[i];
    lossSum += diff * diff;
    dOut[i] = (2 * diff) / nTotal;
  }
  model.backward(cache, dOut, gW, gb);
  return lossSum;
}

function ensureShardPool() {
  if (shardPool) return shardPool;
  shardPool = Array.from({ length: SHARDS }, () => {
    const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    w.onmessage = (e) => {
      const resolve = shardWaits.get(e.data.shardSeq);
      if (resolve) { shardWaits.delete(e.data.shardSeq); resolve(e.data); }
    };
    return w;
  });
  return shardPool;
}

/* shard-side state (when this same script runs as a sub-worker) */
let shard = null;

/* ================================================================ training session */

const sess = {
  model: null, config: null, ctx: null, epoch: 0,
  mask: new Map(),            // "l:o:i" -> original raw value
  running: false, paused: false, stopId: 0,
};

function applyMask() {
  if (!sess.mask.size || !sess.model) return;
  const zero = sess.model.monotone ? -20 : 0;
  for (const key of sess.mask.keys()) {
    const [l, o, i] = key.split(":").map(Number);
    sess.model.W[l][o * sess.model.sizes[l] + i] = zero;
  }
  sess.model.markDirty();
}

const prunedList = () => [...sess.mask.keys()].map((k) => k.split(":").map(Number));

function weightSnapshot() {
  const m = sess.model;
  const weights = m.W.map((_, l) => {
    const fi = m.sizes[l], fo = m.sizes[l + 1];
    const eff = m.effW(l);
    return Array.from({ length: fo }, (_, o) =>
      Array.from({ length: fi }, (_, i) => Math.round(eff[o * fi + i] * 1e4) / 1e4));
  });
  const biases = m.b.map((b) => [...b].map((v) => Math.round(v * 1e4) / 1e4));
  return { weights, biases };
}

function evalSnapshot() {
  const c = sess.ctx;
  const raw = sess.model.forward(c.grid);
  let viol = 0;
  for (let i = 1; i < raw.length; i++) if (raw[i] < raw[i - 1]) viol++;
  viol /= raw.length - 1;
  let cdf, pdf;
  if (c.rectify) [cdf, pdf] = rectifyCdf(raw, c.grid);
  else { cdf = raw; pdf = numericGradient(raw, c.grid).map((v) => Math.max(v, 0)); }
  const sq = new Float64Array(pdf.length);
  for (let i = 0; i < pdf.length; i++) sq[i] = (pdf[i] - c.truthPdf[i]) ** 2;
  return {
    net_cdf: [...cdf].map((v) => Math.round(v * 1e6) / 1e6),
    net_pdf: [...pdf].map((v) => Math.round(v * 1e6) / 1e6),
    ks_truth: ksDistance(cdf, c.truthCdf),
    ks_target: ksDistance(cdf, c.targetCdf),
    ise: trapezoid(sq, c.grid),
    mass: trapezoid(pdf, c.grid),
    violations: viol,
  };
}

function fullSnapshot(loss, elapsed, targetEpoch) {
  return { type: "snapshot", epoch: sess.epoch, epochs: targetEpoch, loss, elapsed,
           pruned: prunedList(), ...evalSnapshot(), ...weightSnapshot() };
}

function cadence(cfg, epochs) {
  const override = Math.round(cfg.snapshot_every || 0);
  return override > 0 ? override : Math.max(1, Math.floor((epochs || 5000) / 150));
}

function setupTraining(cfg) {
  const payload = parzenPayload(cfg);
  const samples = Float64Array.from(payload.samples);
  const grid = Float64Array.from(payload.grid);
  const n = samples.length;

  let targets, targetCdf;
  if (cfg.target === "empirical") {
    // F_n(x_i) = (rank - 0.5) / n
    const order = [...samples.keys()].sort((a, b) => samples[a] - samples[b]);
    targets = new Float64Array(n);
    order.forEach((idx, rank) => { targets[idx] = (rank + 0.5) / n; });
    targetCdf = Float64Array.from(payload.empirical_cdf);
  } else {
    targets = parzenCdf(samples, samples, typeof payload.h === "number" ? payload.h : Float64Array.from(payload.h), cfg.kernel ?? "logistic");
    targetCdf = Float64Array.from(payload.parzen_cdf);
  }

  const epochs = Math.round(cfg.epochs ?? 5000);
  if (!(epochs >= 1 && epochs <= 100000)) throw new Error("epochs must be between 1 and 100000");
  const hidden = (cfg.hidden ?? [32]).map((w) => Math.round(w));
  if (!hidden.length || hidden.length > 6 || hidden.some((w) => w < 1 || w > 256)) {
    throw new Error("hidden layers: 1 to 6 layers, widths 1 to 256");
  }
  const model = new MLP([1, ...hidden, 1], cfg.activation ?? "sigmoid",
                        cfg.monotonicity === "sill", cfg.net_seed ?? 0);

  const nWeights = model.W.reduce((a, w) => a + w.length, 0);
  const M = 256;
  const penaltyPts = new Float64Array(M);
  for (let i = 0; i < M; i++) penaltyPts[i] = grid[0] + ((grid[grid.length - 1] - grid[0]) * i) / (M - 1);
  const eps = (grid[grid.length - 1] - grid[0]) / 1024;
  const penX = new Float64Array(3 * M);   // constant across epochs: [P-e, P, P+e]
  for (let j = 0; j < M; j++) {
    penX[j] = penaltyPts[j] - eps;
    penX[M + j] = penaltyPts[j];
    penX[2 * M + j] = penaltyPts[j] + eps;
  }

  sess.model = model;
  sess.config = cfg;
  sess.epoch = 0;
  sess.mask = new Map();
  sess.ctx = {
    inputs: samples, targets, grid,
    truthCdf: Float64Array.from(payload.truth_cdf),
    truthPdf: Float64Array.from(payload.truth_pdf),
    targetCdf,
    monoW: cfg.monotonicity === "penalty" ? Number(cfg.mono_weight || 0) : 0,
    curvW: Number(cfg.curv_weight || 0),
    rectify: cfg.rectify !== false,
    penaltyPts, eps, penX,
    dP: new Float64Array(3 * M),
    gW: model.W.map((w) => new Float64Array(w.length)),
    gb: model.b.map((b) => new Float64Array(b.length)),
    // 4 fixed shards (bounds depend only on n) + per-shard partial gradients
    shards: Array.from({ length: SHARDS }, (_, k) => {
      const a = Math.floor((k * n) / SHARDS), b = Math.floor(((k + 1) * n) / SHARDS);
      return { inputs: samples.slice(a, b), targets: targets.slice(a, b) };
    }),
    partials: Array.from({ length: SHARDS }, () => ({
      gW: model.W.map((w) => new Float64Array(w.length)),
      gb: model.b.map((b) => new Float64Array(b.length)),
    })),
    // force_sequential is a test hook: both paths compute the same 4-shard reduction,
    // so they must produce bit-identical results on the same JS engine
    parallel: !cfg.force_sequential && n >= PARALLEL_MIN_N && typeof Worker !== "undefined",
    epochs,
    every: cadence(cfg, epochs),
    weightsStride: nWeights > 20000 ? 5 : 1,
    lr: Number(cfg.lr ?? 0.03),
    sgd: cfg.optimizer === "sgd",
    adamM: model.W.map((w) => new Float64Array(w.length)),
    adamV: model.W.map((w) => new Float64Array(w.length)),
    adamMb: model.b.map((b) => new Float64Array(b.length)),
    adamVb: model.b.map((b) => new Float64Array(b.length)),
    adamT: 0,
  };

  if (sess.ctx.parallel) {
    ensureShardPool().forEach((w, k) => {
      const s = sess.ctx.shards[k];
      w.postMessage({
        job: "shard-init", sizes: model.sizes,
        activation: cfg.activation ?? "sigmoid", monotone: cfg.monotonicity === "sill",
        inputs: s.inputs, targets: s.targets, nTotal: n,
      });
    });
  }

  const show = Math.min(n, 250);
  const order = [...samples.keys()].sort((a, b) => samples[a] - samples[b]);
  const pick = Array.from({ length: show }, (_, i) => order[Math.round((i * (n - 1)) / Math.max(show - 1, 1))]);
  postMessage({
    type: "hello",
    grid: payload.grid,
    truth_cdf: payload.truth_cdf, truth_pdf: payload.truth_pdf,
    parzen_cdf: payload.parzen_cdf, parzen_pdf: payload.parzen_pdf,
    target_points: { x: pick.map((i) => samples[i]), y: pick.map((i) => targets[i]),
                     shown: show, total: n },
    parzen_ks: payload.ks_vs_truth,
    parzen_ise: (() => {
      const sq = new Float64Array(grid.length);
      for (let i = 0; i < grid.length; i++) sq[i] = (payload.parzen_pdf[i] - payload.truth_pdf[i]) ** 2;
      return trapezoid(sq, grid);
    })(),
    layer_sizes: model.sizes,
    n_weights: nWeights,
    pruned: prunedList(),
    ...weightSnapshot(),
  });
}

async function trainStep() {
  const c = sess.ctx, m = sess.model;
  const n = c.inputs.length;
  const gW = c.gW, gb = c.gb;
  for (const g of gW) g.fill(0);
  for (const g of gb) g.fill(0);

  // data term: the 4 fixed shards, on the pool or in-place, then reduced in fixed order
  let partials;
  if (c.parallel) {
    partials = await Promise.all(ensureShardPool().map((w) => {
      const seq = ++shardSeq;
      const p = new Promise((resolve) => shardWaits.set(seq, resolve));
      w.postMessage({ job: "shard-grad", seq, W: m.W, b: m.b });
      return p;
    }));
  } else {
    partials = c.shards.map((s, k) => {
      const pk = c.partials[k];
      for (const g of pk.gW) g.fill(0);
      for (const g of pk.gb) g.fill(0);
      return { gW: pk.gW, gb: pk.gb, lossSum: shardGradLocal(m, s.inputs, s.targets, n, pk.gW, pk.gb) };
    });
  }
  let lossSum = 0;
  for (const p of partials) {
    lossSum += p.lossSum;
    for (let l = 0; l < gW.length; l++) {
      const dst = gW[l], src = p.gW[l];
      for (let i = 0; i < dst.length; i++) dst[i] += src[i];
      const dstB = gb[l], srcB = p.gb[l];
      for (let i = 0; i < dstB.length; i++) dstB[i] += srcB[i];
    }
  }
  let loss = lossSum / n;

  // penalties via finite differences at the collocation points (three shifted copies)
  if (c.monoW > 0 || c.curvW > 0) {
    const M = c.penaltyPts.length, e = c.eps;
    const pc = m.forward(c.penX, true);
    const dP = c.dP;
    dP.fill(0);
    for (let j = 0; j < M; j++) {
      const fm = pc.out[j], f0 = pc.out[M + j], fp = pc.out[2 * M + j];
      if (c.monoW > 0) {
        const slope = (fp - f0) / e;
        if (slope < 0) {
          loss += (c.monoW * -slope) / M;
          dP[2 * M + j] += -c.monoW / (e * M);
          dP[M + j] += c.monoW / (e * M);
        }
      }
      if (c.curvW > 0) {
        const curv = (fp - 2 * f0 + fm) / (e * e);
        loss += (c.curvW * curv * curv) / M;
        const k = (2 * c.curvW * curv) / (e * e * M);
        dP[2 * M + j] += k;
        dP[M + j] += -2 * k;
        dP[j] += k;
      }
    }
    m.backward(pc, dP, gW, gb);
  }
  m.chainMonotone(gW);

  // optimizer step
  const lr = c.lr;
  if (c.sgd) {
    for (let l = 0; l < m.W.length; l++) {
      const w = m.W[l], g = gW[l];
      for (let i = 0; i < w.length; i++) w[i] -= lr * g[i];
      const b = m.b[l], gbl = gb[l];
      for (let i = 0; i < b.length; i++) b[i] -= lr * gbl[i];
    }
  } else {
    const b1 = 0.9, b2 = 0.999, epsA = 1e-8;
    const t = ++c.adamT;
    const corr1 = 1 - Math.pow(b1, t), corr2 = 1 - Math.pow(b2, t);
    for (let l = 0; l < m.W.length; l++) {
      const w = m.W[l], g = gW[l], mm = c.adamM[l], vv = c.adamV[l];
      for (let i = 0; i < w.length; i++) {
        mm[i] = b1 * mm[i] + (1 - b1) * g[i];
        vv[i] = b2 * vv[i] + (1 - b2) * g[i] * g[i];
        w[i] -= (lr * (mm[i] / corr1)) / (Math.sqrt(vv[i] / corr2) + epsA);
      }
      const b = m.b[l], gbl = gb[l], mb = c.adamMb[l], vb = c.adamVb[l];
      for (let i = 0; i < b.length; i++) {
        mb[i] = b1 * mb[i] + (1 - b1) * gbl[i];
        vb[i] = b2 * vb[i] + (1 - b2) * gbl[i] * gbl[i];
        b[i] -= (lr * (mb[i] / corr1)) / (Math.sqrt(vb[i] / corr2) + epsA);
      }
    }
  }
  m.markDirty();   // weights changed: invalidate the cached softplus weights
  applyMask();     // pruned connections stay pruned through training
  return loss;
}

function runEpochs(nEpochs) {
  const myId = ++sess.stopId;
  const targetEpoch = nEpochs === null ? null : sess.epoch + nEpochs;
  const t0 = performance.now();
  let lossVal = null, snaps = 0;
  sess.running = true;
  applyMask();

  const chunk = async () => {
    if (myId !== sess.stopId) return;                 // superseded / stopped
    if (sess.paused) { setTimeout(chunk, 60); return; }
    const c = sess.ctx;
    const start = performance.now();
    while (performance.now() - start < 30) {
      if (targetEpoch !== null && sess.epoch >= targetEpoch) break;
      sess.epoch++;
      lossVal = await trainStep();
      if (myId !== sess.stopId) return;               // stopped while awaiting the shards
      if (sess.epoch % c.every === 0 || sess.epoch === targetEpoch) {
        snaps++;
        const elapsed = (performance.now() - t0) / 1000;
        if (snaps % c.weightsStride === 0 || sess.epoch === targetEpoch) {
          postMessage(fullSnapshot(lossVal, elapsed, targetEpoch));
        } else {
          postMessage({ type: "snapshot", epoch: sess.epoch, epochs: targetEpoch,
                        loss: lossVal, elapsed, ...evalSnapshot() });
        }
      }
    }
    if (targetEpoch !== null && sess.epoch >= targetEpoch) { finish(false); return; }
    setTimeout(chunk, 0);
  };

  const finish = (stopped) => {
    sess.running = false;
    const elapsed = (performance.now() - t0) / 1000;
    postMessage(fullSnapshot(lossVal, elapsed, targetEpoch));
    postMessage({ type: "done", stopped, epoch: sess.epoch, elapsed });
  };
  sess.finish = finish;
  setTimeout(chunk, 0);
}

function togglePrune(cmd, msg) {
  if (!sess.model) throw new Error("no model yet; start a training run first");
  const { l, o, i } = msg;
  const fi = sess.model.sizes[l];
  const w = sess.model.W[l];
  if (!w || !(o >= 0 && o < sess.model.sizes[l + 1] && i >= 0 && i < fi)) {
    throw new Error("connection index out of range");
  }
  const key = `${l}:${o}:${i}`;
  if (cmd === "prune" && !sess.mask.has(key)) {
    sess.mask.set(key, w[o * fi + i]);
    applyMask();
  } else if (cmd === "unprune" && sess.mask.has(key)) {
    w[o * fi + i] = sess.mask.get(key);
    sess.mask.delete(key);
    sess.model.markDirty();
  }
  if (!sess.running) postMessage(fullSnapshot(null, 0, null));
}

/* ================================================================ message router */

self.onmessage = (e) => {
  const msg = e.data;
  try {
    if (msg.job === "shard-init") {
      // this instance is a gradient sub-worker: hold one fixed shard of the training set
      const model = new MLP(msg.sizes, msg.activation, msg.monotone, 0);
      shard = {
        model, inputs: msg.inputs, targets: msg.targets, nTotal: msg.nTotal,
        gW: model.W.map((w) => new Float64Array(w.length)),
        gb: model.b.map((b) => new Float64Array(b.length)),
      };
      return;
    }
    if (msg.job === "shard-grad") {
      const m = shard.model;
      for (let l = 0; l < m.W.length; l++) { m.W[l].set(msg.W[l]); m.b[l].set(msg.b[l]); }
      m.markDirty();
      for (const g of shard.gW) g.fill(0);
      for (const g of shard.gb) g.fill(0);
      const lossSum = shardGradLocal(m, shard.inputs, shard.targets, shard.nTotal, shard.gW, shard.gb);
      postMessage({ shardSeq: msg.seq, gW: shard.gW, gb: shard.gb, lossSum });
      return;
    }
    if (msg.job === "parzen") {
      try {
        postMessage({ id: msg.id, result: parzenPayload(msg.cfg) });
      } catch (err) {
        postMessage({ id: msg.id, error: err.message });
      }
      return;
    }
    const cmd = msg.cmd;
    if (cmd === "start") {
      if (sess.running) { postMessage({ type: "error", message: "already training; stop first" }); return; }
      sess.paused = false;
      setupTraining(msg.config);
      runEpochs(sess.ctx.epochs);
    } else if (cmd === "continue") {
      if (sess.running) { postMessage({ type: "error", message: "already training" }); return; }
      if (!sess.ctx) { postMessage({ type: "error", message: "nothing to continue; train first" }); return; }
      if (msg.snapshot_every) sess.ctx.every = Math.max(1, Math.round(msg.snapshot_every));
      sess.paused = false;
      runEpochs(msg.epochs ? Math.round(msg.epochs) : null);
    } else if (cmd === "pause") {
      sess.paused = true;
      postMessage({ type: "status", state: "paused" });
    } else if (cmd === "resume") {
      sess.paused = false;
      postMessage({ type: "status", state: "running" });
    } else if (cmd === "stop") {
      if (sess.running) { sess.stopId++; sess.paused = false; sess.finish?.(true); }
    } else if (cmd === "prune" || cmd === "unprune") {
      togglePrune(cmd, msg);
    } else if (cmd === "save") {
      if (!sess.model) { postMessage({ type: "error", message: "nothing to save yet; start a training run first" }); return; }
      postMessage({
        type: "checkpoint", name: msg.name || "run",
        data: { config: sess.config, epoch: sess.epoch, pruned: prunedList(), ...weightSnapshot() },
      });
    }
  } catch (err) {
    postMessage({ type: "error", message: err.message });
    sess.running = false;
  }
};
