// Self-check: run with `node test.mjs`. Exercises the math and the worker training
// engine end to end (the worker module runs in Node via two tiny global stubs).

import assert from "node:assert";
import { DISTRIBUTIONS, KERNELS, makeMixture, makeRng, parzenCdf, parzenPdf,
         silverman, trapezoid, ksDistance, numericGradient } from "./math.js";

// --- every distribution family: pdf integrates to ~1, cdf is monotone 0→1, sampler is seeded
for (const [name, fam] of Object.entries(DISTRIBUTIONS)) {
  const mix = makeMixture([{ type: name, params: { ...fam.params }, weight: 1 }]);
  const g = mix.grid(2001);
  const pdf = Float64Array.from(g, mix.pdf);
  const cdf = Float64Array.from(g, mix.cdf);
  assert(Math.abs(trapezoid(pdf, g) - 1) < 0.02, `${name}: pdf mass`);
  for (let i = 1; i < cdf.length; i++) assert(cdf[i] >= cdf[i - 1] - 1e-12, `${name}: cdf monotone`);
  assert(cdf[0] < 0.02 && cdf[cdf.length - 1] > 0.98, `${name}: cdf range`);
  const a = mix.sample(50, makeRng(7)), b = mix.sample(50, makeRng(7));
  assert.deepEqual([...a], [...b], `${name}: seeded sampling deterministic`);
}

// --- every window shape: estimate integrates to ~1 and pdf is the derivative of the cdf
const mix = makeMixture([{ type: "gaussian", params: { mean: 0, std: 1 }, weight: 1 }]);
const samples = mix.sample(800, makeRng(0));
const grid = mix.grid(1501);
for (const k of Object.keys(KERNELS)) {
  const c = parzenCdf(grid, samples, 0.35, k);
  const p = parzenPdf(grid, samples, 0.35, k);
  assert(Math.abs(trapezoid(p, grid) - 1) < 0.03, `${k}: parzen mass`);
  const fd = numericGradient(c, grid);
  let worst = 0;
  for (let i = 0; i < p.length; i++) worst = Math.max(worst, Math.abs(fd[i] - p[i]));
  assert(worst < 0.03, `${k}: pdf = dCDF/dx (worst ${worst})`);
}
const ks = ksDistance(parzenCdf(grid, samples, silverman(samples), "logistic"),
                      Float64Array.from(grid, mix.cdf));
assert(ks < 0.06, `silverman parzen close to truth (ks ${ks})`);

// --- worker engine in Node: stub the worker globals, then drive the message protocol
const frames = [];
globalThis.self = globalThis;
globalThis.postMessage = (m) => frames.push(m);
await import("./worker.js");

const send = (m) => self.onmessage({ data: m });
const waitFor = (type) => new Promise((res) => {
  const iv = setInterval(() => {
    const f = frames.find((x) => x.type === type);
    if (f) { clearInterval(iv); res(f); }
  }, 10);
});

const CFG = {
  components: [{ type: "gaussian", params: { mean: 0, std: 1 }, weight: 1 }],
  n: 400, seed: 0, kernel: "logistic", strategy: "silverman",
  hidden: [16], activation: "sigmoid", optimizer: "adam", lr: 0.05,
  epochs: 400, target: "parzen", monotonicity: "none", rectify: true, net_seed: 0,
};
send({ cmd: "start", config: CFG });
const hello = await waitFor("hello");
assert.deepEqual(hello.layer_sizes, [1, 16, 1]);
let done = await waitFor("done");
const snaps = frames.filter((f) => f.type === "snapshot" && f.loss != null);
assert(snaps.length > 5, "snapshots streamed");
assert(snaps.at(-1).loss < snaps[0].loss / 5, `loss decreased (${snaps[0].loss} → ${snaps.at(-1).loss})`);
assert(snaps.at(-1).ks_truth < 0.08, `net close to truth (ks ${snaps.at(-1).ks_truth})`);
assert(Math.abs(snaps.at(-1).mass - 1) < 1e-6, "rectified mass = 1");
assert(snaps.at(-1).violations === 0, "rectified: no violations");

// prune while idle → immediate re-eval, weight pinned at zero; unprune restores it
frames.length = 0;
send({ cmd: "prune", l: 0, o: 3, i: 0 });
let snap = frames.find((f) => f.type === "snapshot");
assert.equal(snap.weights[0][3][0], 0, "pruned weight is zero");
assert.deepEqual(snap.pruned, [[0, 3, 0]]);

// continue (bounded here, so the test terminates) keeps the mask and advances the epoch
frames.length = 0;
send({ cmd: "continue", epochs: 100, snapshot_every: 20 });
done = await waitFor("done");
assert.equal(done.epoch, 500, "continued from epoch 400 to 500");
const last = frames.filter((f) => f.type === "snapshot").at(-1);
assert.equal(last.weights[0][3][0], 0, "mask survives continued training");

frames.length = 0;
send({ cmd: "unprune", l: 0, o: 3, i: 0 });
snap = frames.find((f) => f.type === "snapshot");
assert(snap.weights[0][3][0] !== 0, "unprune restores the original weight");

// Sill mode trains and is monotone by construction (raw violations = 0 without rectify)
frames.length = 0;
send({ cmd: "start", config: { ...CFG, monotonicity: "sill", rectify: false, epochs: 200 } });
await waitFor("done");
const sill = frames.filter((f) => f.type === "snapshot" && f.loss != null).at(-1);
assert.equal(sill.violations, 0, "Sill: monotone by construction");


// shard-reduced gradient: two identical runs must match to the last bit (n above the
// parallel threshold so the 4-shard path is exercised; Node uses the sequential fallback,
// which is identical by construction to the parallel one)
const finals = [];
for (let r = 0; r < 2; r++) {
  frames.length = 0;
  send({ cmd: "start", config: { ...CFG, n: 5000, epochs: 150 } });
  await waitFor("done");
  finals.push(frames.filter((f) => f.type === "snapshot" && f.loss != null).at(-1).loss);
}
assert.strictEqual(finals[0], finals[1], "bit-identical reruns");
console.log("deterministic final loss @ n=5000:", finals[0].toPrecision(17));


// the course schedule h1/sqrt(n): correct h, and near the statistical floor on the trimodal
{
  const tri = [
    { type: "gaussian", params: { mean: -2, std: 0.5 }, weight: 0.3 },
    { type: "gaussian", params: { mean: 1, std: 1 }, weight: 0.5 },
    { type: "gaussian", params: { mean: 4, std: 0.3 }, weight: 0.2 }];
  frames.length = 0;
  const id = 991;
  const wait = new Promise((res) => {
    const iv = setInterval(() => {
      const f = frames.find((x) => x.id === id);
      if (f) { clearInterval(iv); res(f); }
    }, 10);
  });
  send({ job: "parzen", id, cfg: { components: tri, n: 1000, seed: 0, kernel: "logistic",
                                   strategy: "sqrt_n", h1: 3 } });
  const { result } = await wait;
  assert(Math.abs(result.h - 3 / Math.sqrt(1000)) < 1e-12, "h = h1/sqrt(n)");
  assert(result.ks_vs_truth < 0.04, `sqrt_n near the floor on the trimodal (ks ${result.ks_vs_truth})`);
  console.log("sqrt_n rule @ n=1000, h1=3: KS =", result.ks_vs_truth.toFixed(4));
}

console.log("all checks passed");
process.exit(0);
