# parzen-lab

An interactive lab for **nonparametric density estimation** and **neural CDF distillation**.
Build a probability distribution, watch a Parzen-window estimate of it assemble itself sample
by sample, then train a small neural network to learn the estimated CDF, live, weight by weight.

**▶ Try it: [gianeh.github.io/parzen-lab](https://gianeh.github.io/parzen-lab/)**

Everything runs in your browser (plain JavaScript + a Web Worker). No backend, no build step,
no dependencies, nothing leaves your machine. Made for AI and statistics courses: every knob
of the classic pipeline *samples → kernel density estimate → neural regressor* is exposed,
animated, and scored against a known ground truth.

## The three stages

**1 · Build the true distribution.** Compose a mixture of components (Gaussian, uniform,
exponential, Laplace, Student-t) with live pdf/CDF preview. Since the truth is known in closed
form, every error you see downstream is real, not eyeballed.

**2 · Estimate it with a Parzen window.** Draw n seeded samples and watch the estimate being
built one window at a time. Choose the window shape (logistic, gaussian, box, Epanechnikov,
triangular) and the window-size strategy: the classic fixed schedule h₁/√n (the default),
manual, Silverman, variance-matched, adaptive Abramson, likelihood cross-validation, or
least-squares cross-validation. The Kolmogorov-Smirnov gap against the truth is computed
for you.

**3 · Distill it into a neural network.** A small MLP regresses the estimated CDF on the
sample points only; the density is recovered as the derivative of the network. Configure
layers, activation, optimizer, training target (Parzen or empirical CDF), monotonicity
strategy (none, soft penalty, Sill construction) and downstream rectification. Then watch it
learn: live loss and KS charts, the fit curve over the training labels, and the network itself
with weights drawn as colored edges.

Extra controls that make it a lab and not a demo:

- **Continue** training from the current epoch, unbounded, until you stop it; pause and
  resume at will; override how often statistics are streamed to the charts.
- **Prune connections by clicking them** in the network view and watch the learned CDF react
  instantly; pruned weights stay at zero through further training; click again to restore.
- Every figure expands into a modal with wheel zoom, drag pan, and crosshair readouts.
- Fixed seeds make every run exactly reproducible; the "random" toggle draws a fresh seed and
  shows it, so even random runs can be replayed.
- Checkpoints download as JSON (weights, config, epoch, pruned connections).

## How it works

| file | role |
|---|---|
| `math.js` | all the numerics: seeded RNG, special functions, distribution families, Parzen windows, window-size selectors |
| `worker.js` | a Web Worker with the Parzen jobs and the MLP training engine (hand-rolled forward/backprop, Adam/SGD) |
| `app.js` | the UI: charts, network view, modals, controls |
| `index.html`, `style.css` | one page, one stylesheet, no framework |

Two implementation notes worth knowing. The monotonicity and curvature penalties use finite
differences at collocation points instead of higher-order autodiff, so plain backprop covers
them. And the three registries (`DISTRIBUTIONS`, `KERNELS`, `STRATEGIES` in `math.js`) are the
extension points: add an entry and the UI picks it up.

## Run locally

Any static file server works (the Web Worker just needs an http origin):

```bash
git clone https://github.com/Gianeh/parzen-lab.git
cd parzen-lab
python3 -m http.server 8090        # then open http://localhost:8090
```

Self-check of the math and the training engine (Node 18+):

```bash
node test.mjs
```

## Background

parzen-lab grew out of a university project on estimating CDFs with Parzen windows and
distilling them into sigmoidal networks (Magdon-Ismail & Atiya, 2002, is the classical
reference for the network-learns-the-CDF idea). The lab's defaults follow that study's
findings: Silverman over-smooths multimodal densities, cross-validation wins at small n and
variance-matched at large n, Adam is what makes the tiny MLP a faithful regressor, and
downstream rectification is the cheapest way to guarantee a monotone CDF with a unit-mass
density.

## License

[MIT](LICENSE)
