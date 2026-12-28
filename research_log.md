# Research Log

> How to use this file: the **Project summary** and **Pre-registration** sections at the top are living
> documents. Everything below the line "Dated entries" is a diary: add new entries at the bottom and
> never edit old ones. If I change my mind, I write a new entry saying so.

---

## Project summary

**Research question.** How does the amount of label noise change what a neural network's weights look
like at the end of training, layer by layer?

**Background.** Zhang et al. (2017), "Understanding deep learning requires rethinking generalization",
showed that standard CNNs can reach ~100% training accuracy on CIFAR-10 even when the labels are random,
while test accuracy stays at chance (10%). Training takes longer, and generalisation error grows, as
more labels are corrupted. The paper shows *that* this happens, but not what it looks like inside the
network. Weights are where memorising (fitting noise) and learning (finding real patterns) would have
to leave a trace, so this project looks there.

**Method in one paragraph.**
1. Replicate the paper's three findings at small scale: a small CNN on a fixed 10k CIFAR-10 subset, label
   corruption p in {0, 25, 50, 75, 100}%, 3 seeds each (15 runs), identical hyperparameters throughout.
2. For each weight layer, measure (a) how far the weights moved from initialisation and (b) the shape of
   the singular-value spectrum (stable rank, effective rank), for both the weights W and the update
   dW = W - W0.
3. Compare conditions at the end of training, at a matched epoch, and at a matched training loss, because
   noisy runs train for longer and would otherwise move further simply by taking more steps.
4. Record gradient norms, gradient alignment and path length as **exploratory** context for interpreting
   the weight results.

**What success looks like.** The paper's three panels reproduced; H1 and H2 reported honestly (supported,
not supported, or mixed) with every seed visible; a 2-4 page write-up with limitations and a self-review.

### Roadmap and status

| Phase | What | Status |
|---|---|---|
| 1 | Kaggle + GitHub environment | Done |
| 2 | Data: subset, preprocessing, label corruption, baselines | Done |
| 3 | Model + weight-access tools + initial spectra | In progress |
| 4 | Training loop with instrumentation | Not started |
| 5 | Sanity checks; metrics code and its tests | Not started |
| 6 | Pilot runs; lock hyperparameters and milestone thresholds | Not started |
| 7 | The 15-run sweep | Not started |
| 8-9 | Reproduce the three panels; judge the replication | Not started |
| 10 | Weight and spectral analysis | Not started |
| 11 | Write-up and self-review | Not started |

---

## Pre-registration

### Original wording (2026-11-06, first commit 2bed1ab, kept verbatim for the record)

> Hypothesis: The more the label noise the more change will be observed in the weights from
> initialisation. Heavier label noise will lead to a higher effective rank.

### Sharpened version (recorded 2026-12-25, before any training run has been done)

The original wording was too vague to test ("change" in what, in which layers, compared how?). These are
the same two ideas stated so that a result can clearly support or contradict them.

**H1 (movement).** For each weight layer, the relative distance moved from initialisation,
`||W - W0||_F / ||W0||_F`, increases with the noise level p. I expect the effect to be largest in the
fully connected layers (fc1 especially).

*Why I expect this:* with clean labels, many images share structure, so a few shared weight changes help
many examples at once. With random labels there is nothing shared; each example must be fitted
individually, which should need more, and more varied, weight changes.

*Why it could be false:* (a) gradients from unrelated examples partly cancel, so each step is a mostly
random direction; many random steps add up to a smaller net displacement than the same number of aligned
steps; (b) clean data has to learn real features, which may move the early conv layers more, while
noise is memorised mostly in the fc layers, so the layers could show opposite trends; (c) a very
wide network can fit data while moving little relative to its initial size.

**H2 (spectrum).** At the end of training, the effective rank of the weight update dW, and of W itself,
increases with p.

*Why I expect this:* memorising unrelated examples needs many independent directions, while learning
shared structure should concentrate the change in a few strong directions (a low effective rank).

*Why it could be false:* at initialisation W is a random matrix whose effective rank is already close to
its maximum, so W may have little room to rise. That is why dW is also measured: it isolates what training
added.

**Null.** No systematic trend in either quantity across noise levels.

**Decision rule (written in advance).** With only 3 seeds I will not rely on p-values. A hypothesis counts
as *supported* for a layer if (i) the mean values increase across the five noise levels, and (ii) the
difference between p=0 and p=100 has the same sign in all 3 seeds. It is *partly supported* if the trend
is monotone except for one adjacent pair that lies within the seed-to-seed spread. Otherwise it is *not
supported*. All individual seeds are plotted, not just mean +/- std.

**What would change my mind.** The trend disappears when conditions are compared at matched epoch or
matched training loss (it was only an effect of longer training); the trend appears in only one seed; or
the ordering reverses with a different (but reasonable) definition of effective rank.

### Confirmatory versus exploratory

- **Confirmatory:** H1 and H2 only.
- **Exploratory (no predictions, labelled as such in every figure):** per-layer gradient norms; gradient
  alignment (cosine similarity between gradients of two disjoint data chunks at the same weights); path
  length (sum of every step's size) versus net displacement (final distance from W0); bias distance moved.
  Purpose: to help interpret H1, e.g. do noisy runs move farther because they take more steps, or because
  their steps are more or less directed?

### Definitions (fixed now so the analysis cannot drift)

- **Weight matrix view.** Each layer's weight is reshaped to 2-D, `out x (everything else)`. For conv
  layers `(out, in, k, k)` becomes `out x (in*k*k)`. Shapes: conv1 64x27, conv2 128x576, conv3 256x1152,
  fc1 512x4096, fc2 10x512.
- **Singular values** `s_1 >= s_2 >= ...` of that matrix: the stretch factors of the layer along
  perpendicular directions. The list of all of them is the layer's *spectrum*.
- **Stable rank** = `||W||_F^2 / ||W||_2^2` = `sum(s_i^2) / s_1^2`. A cheap measure of how dominated the
  matrix is by its top direction.
- **Effective rank** = `exp(H)`, where `H = -sum(p_i * ln p_i)` and `p_i = s_i / sum(s_j)`.
  (singular values normalised directly, *not* squared). Roughly "how many singular values really
  contribute"; ranges from 1 to min(rows, cols).
- **Distance moved** = `||W - W0||_F`, reported both absolute and relative to `||W0||_F`.
- **W0** = the weights immediately after construction with the init seed, before any training step.
- **Noise level p** = fraction of training labels *selected* for replacement. Replacement labels are drawn
  uniformly from all 10 classes, so about 10% of selected labels are unchanged and the real changed
  fraction is about 0.9p.
- **Train accuracy** is measured against the labels the network is trained on (the corrupted ones).
  Agreement with the true labels is logged separately.

### Fixed choices

Fixed so far: subset (seed 0, stratified, 1000 per class, same for all runs); normalisation statistics
from the training subset; corruption rule and seed scheme (below); test labels never corrupted.

Proposed model (to be confirmed in Phase 3): 3 conv blocks (3x3 conv, padding 1, ReLU, 2x2 max-pool) with
64/128/256 channels, then fc 4096 -> 512 -> 10, biases on, no BatchNorm, no dropout, PyTorch default
initialisation, raw logits out.

To be fixed in pilot runs (Phase 6) using a pilot seed that is *not* used in the final runs, judged on
training behaviour only, never on test accuracy: optimiser, learning rate, batch size, epoch cap,
milestone loss thresholds. Once fixed they are identical for all 15 runs.

### Limitations known in advance

One dataset, one architecture, a 10k subset (not 50k), 3 seeds, one definition of effective rank, one
optimiser setting. The corruption rule differs slightly from the paper (exact count instead of
independent per-label probability). These go in the write-up.

---

## Dated entries

## 2026-11-06 - Phase 1: Kaggle environment check

**Goal:** Confirm Kaggle can pull my repo and see a GPU.

**Environment:** Kaggle notebook, 2x Tesla T4 (15 GB each), driver 580.178.04. Using GPU 0 only.
Python 3.13.16, torch 2.11.0 (CUDA cu130), torchvision 0.26, numpy 2.1.3.

**Code version:** repo at commit 2bed1ab (first commit, only research_log.md).

**Result:** Clone worked; GPU visible. Repo is public, Kaggle internet on.

**Next:** Phase 2, data.

## 2026-11-07 - Phase 2, Steps 1-2: loading CIFAR-10 and the fixed 10k subset

**Goal:** Load CIFAR-10 and build one fixed 10,000-image training subset that every run will use.

**Subset rule:** stratified, 1000 images per class, drawn without replacement, subset seed = 0. The
indices are saved in `assets/subset_indices.npy` and committed to git. The subset is the same in all 15
runs; only label corruption and weight initialisation vary between runs.

**Why a saved file:** the seed alone would reproduce the subset only as long as NumPy's random generator
stays the same across versions. The file is the permanent definition.

**Workflow note:** the file was generated in Kaggle, downloaded, saved locally and pushed to git.

## 2026-11-09 - Phase 2, Step 3: inspecting the data

**Goal:** Look at the data before touching a model, to catch mislabelled images, scrambled axes or a wrong
value range.

**Images and labels:** all 25 images checked matched their labels. (The images look pixelated because
they are only 32x32, which is expected for CIFAR-10.)

**Class counts:** 1000 for each of the ten classes (airplane, automobile, bird, cat, deer, dog, frog,
horse, ship, truck).

**Shape, dtype, range, channel means:** shape (10000, 32, 32, 3) = (images, height, width, channels);
dtype uint8; pixel range 0-255; per-channel means (0-1 scale) approx [0.491, 0.483, 0.446].

## 2026-11-09 - Phase 2, Step 4: preprocessing

**Goal:** Turn raw CIFAR arrays into what a PyTorch CNN needs: float32 tensors, channels first, each
colour channel standardised, labels as int64.

**What changed:** images from numpy (10000, 32, 32, 3) uint8 to torch (10000, 3, 32, 32) float32; labels to
int64. Normalisation statistics come from the **training subset only** and are then applied unchanged to the
test set (so test statistics are not computed from test data).

**Statistics used:** mean [0.4913, 0.4827, 0.4464], std [0.2469, 0.2437, 0.2624].

**Result:** normalised train mean ~0 (about 1e-6) and std 1.0000 per channel. Normalised test mean
[0.0120, 0.0098, 0.0151], std [0.9989, 0.9967, 0.9970]. The test values are close to 0 and 1 but not exact,
which is expected because they were scaled with training statistics.

**Checks:** round trip (undo the normalisation and compare with the raw pixels) passed; labels still match
the subset after the dtype change.

## 2026-11-09 - Phase 2, Steps 5-6: label corruption and its verification

**Goal:** Corrupt a fraction p of the training labels, reproducibly, and verify the corruption does exactly
what is intended.

**Design decisions**
- Exactly `round(p * N)` training labels are selected (not independent per-label coin flips). This is a
  small, deliberate difference from the paper; it removes seed-to-seed variation in the corruption level.
- Each selected label is replaced by a class drawn uniformly from all 10, so about 10% of selected labels
  are unchanged and the real changed fraction is about 0.9p.
- Nested corruption: one random permutation and one set of random labels per seed, so within a seed the
  25% set is contained in the 50% set, and so on. This makes noise levels comparable, since each step up
  is "more of the same corruption".
- Seeds: subset = 0; corruption = 100 + s; weight initialisation = 200 + s, for run s in {0, 1, 2}. They
  are kept separate so their roles can never be confused.
- Corruption is applied to training labels only; test labels are never touched.

**Measured (corruption seed 100):**

| p | selected | changed | agree with truth |
|---|---|---|---|
| 0.00 | 0.0000 | 0.0000 | 1.0000 |
| 0.25 | 0.2500 | 0.2251 | 0.7749 |
| 0.50 | 0.5000 | 0.4486 | 0.5514 |
| 0.75 | 0.7500 | 0.6749 | 0.3251 |
| 1.00 | 1.0000 | 0.8981 | 0.1019 |

*How to read it:* "changed" should be about 0.9 x "selected" (0.225, 0.450, 0.675, 0.900), within roughly
0.003 of that by chance. All five rows are. "Agree with truth" is also what a network that perfectly fits
the noisy labels would score against the true training labels.

**Checks passed:** p=0 identical to truth; original labels unmodified; same seed gives identical output;
different seed gives different output; nesting holds; labels all in 0-9; test labels untouched.
At p=1 the class counts were approximately uniform: [record the ten counts here].

## 2026-11-11 - Phase 2, Step 7: chance baselines

- Test set has 1000 images per class.
- Always predicting one fixed class: accuracy 0.1000 for every class.
- Uniform random guessing (100 repeats): mean 0.0998, std 0.0030 (theory predicts about 0.003).
- Chance loss ln(10) = 2.3026: what a model that gives all ten classes equal probability scores.
- **Interpretation rule, written before training:** at p=1.0, test accuracy should fall within about
  9.4-10.6% (two standard deviations around chance). A clearly higher value points to leakage or a bug.
- **Prediction, written before training:** a network that fits the noisy labels perfectly should agree with
  the *true* training labels about 1 - 0.9p of the time (about 10% at p=1).

## 2026-11-12 (decided) / 2026-12-25 (recorded) - Methodology amendment, before any training run

**H1 and H2 unchanged** and remain the only confirmatory hypotheses (sharpened wording in the
Pre-registration section).

**Added, exploratory, no predictions:** per-layer gradient norms, gradient alignment, path length versus net
displacement, bias distance moved. Purpose: help interpret H1.

**Matched comparisons:** weight metrics are compared at end of training, at a matched epoch, and at matched
training loss (the first epoch at which training loss drops below fixed thresholds), because noisy runs
train for longer.

**Effective rank is computed for both W and dW = W - W0**, since W0 already has a near-maximal effective rank.

**Measure on the fly:** light per-epoch metrics during training; full weights saved only at initialisation,
at the loss milestones, and at the end (large checkpoints stored as Kaggle output, not in git).

## Problems encountered and how they were fixed

Failures are data. Recording them saves time later.

1. **git push rejected ("Password authentication is not supported").** GitHub no longer accepts account
   passwords over HTTPS. Fixed by [fill in: credential manager browser sign-in / personal access token].
2. **Bug caught in review before running:** `load_cifar10` had `train=False` for both datasets, so the
   "training" set would have been the 10,000-image test set. No error is raised; only `len()` reveals it.
3. **Saving indices:** `np.save` had been placed inside the class loop (saving the wrong array, ten times)
   with an unquoted path, and the function was missing `return`.
4. **`FileNotFoundError` for `assets/subset_indices.npy` on Kaggle:** git does not track empty folders, so
   the fresh clone had no `assets/` folder. Fixed with `os.makedirs("assets", exist_ok=True)`.
5. **`ImportError` for a new function:** Python caches modules after first import, so a later `git pull`
   was not seen. Fix: pull before importing, restart the session, or `importlib.reload`.
6. **`%load_ext autoreload` fails on Kaggle (Python 3.13):** the extension imports the removed `imp`
   module. Use `importlib.reload` instead.

## 2026-12-28 - Phase 3: the model, the weight tools, and the initial spectra

**Goal:** Build the CNN and the helpers for reading and snapshotting its weights, then verify
everything *before any training*. At no point in this phase was a single weight updated by
learning: the model was only built, inspected and (for the loss check) run forward.

### 1. The model (`src/model.py`)

SmallCNN: three conv blocks (3x3 conv, padding 1, ReLU, 2x2 max-pool) with 64 / 128 / 256 channels,
then fc 4096 -> 512 -> 10. Biases on; no BatchNorm; no dropout; PyTorch default initialisation;
raw logits out (no softmax, because CrossEntropyLoss applies it internally).

Hand calculation (done before coding), all matched by the code:

| Layer | Input (C,H,W) | Output | Parameters | Matrix view (rows x cols) |
|---|---|---|---|---|
| conv1 | (3,32,32) | (64,32,32) | 1,792 | 64 x 27 |
| pool | (64,32,32) | (64,16,16) | 0 | |
| conv2 | (64,16,16) | (128,16,16) | 73,856 | 128 x 576 |
| pool | (128,16,16) | (128,8,8) | 0 | |
| conv3 | (128,8,8) | (256,8,8) | 295,168 | 256 x 1152 |
| pool | (256,8,8) | (256,4,4) | 0 | |
| flatten | (256,4,4) | 4096 | 0 | |
| fc1 | 4096 | 512 | 2,097,664 | 512 x 4096 |
| fc2 | 512 | 10 | 5,130 | 10 x 512 |
| **Total** | | | **2,473,610** | |

fc1 holds 84.8% of all parameters. With 10,000 training images this is about 250 parameters per
image, so the network has far more capacity than data, the condition under which Zhang et al.
show random labels can be fitted.

### 2. Weight helpers (`src/weights.py`)

`get_weight_layers(model)` returns the five (name, weight) pairs in order, `matrix_view(w)` reshapes a
weight to `out x (everything else)`, and `snapshot(model)` returns independent copies of all ten
parameters (weights and biases).

### 3. Verification results (init seed 200 unless stated)

| Check | Result |
|---|---|
| Parameter count, code vs hand | 2,473,610 both |
| Number of named parameters | 10 (weight and bias for 5 layers) |
| Output shape for a batch of 8 | (8, 10) |
| Output is raw logits (row sums are not 1) | Yes |
| Every parameter receives a gradient after backward() | Yes (empty list of parameters without grad) |
| Intermediate shape trace, layer by layer | Matches the hand table exactly |
| Matrix views | conv1 (64,27), conv2 (128,576), conv3 (256,1152), fc1 (512,4096), fc2 (10,512): all OK |
| Snapshot independence (against an independent copy taken before the change) | snapshot unchanged: True; live model changed: True |
| Snapshot contains weights and biases | True (10 entries) |
| Same seed gives identical weights | True |
| Different seed gives different weights | True |
| Initial loss, first 256 training images, true labels | 2.3045 (chance level ln 10 = 2.3026) |

**Initial weight scale.** PyTorch's default init draws weights uniformly from [-b, b] with
b = 1/sqrt(fan_in), whose standard deviation is 1/sqrt(3 * fan_in). fan_in = number of inputs to one
output unit (in x k x k for conv, in_features for linear).

| Layer | fan_in | Predicted std | Measured std | Ratio |
|---|---|---|---|---|
| conv1 | 27 | 0.11111 | 0.11329 | 1.020 |
| conv2 | 576 | 0.02406 | 0.02402 | 0.999 |
| conv3 | 1152 | 0.01701 | 0.01702 | 1.000 |
| fc1 | 4096 | 0.00902 | 0.00902 | 1.000 |
| fc2 | 512 | 0.02552 | 0.02541 | 0.996 |

**Initial spectra of the weight matrices (seed 200).**

| Layer | Matrix | Stable rank (measured) | Stable rank (predicted) | Effective rank | Max possible | Effective / max |
|---|---|---|---|---|---|---|
| conv1 | 64 x 27 | 11.8 | 9.9 | 25.3 | 27 | 94% |
| conv2 | 128 x 576 | 60.2 | 59.1 | 124.3 | 128 | 97% |
| conv3 | 256 x 1152 | 120.3 | 118.3 | 248.4 | 256 | 97% |
| fc1 | 512 x 4096 | 279.5 | 279.5 | 503.7 | 512 | 98% |
| fc2 | 10 x 512 | 8.4 | 7.7 | 10.0 | 10 | about 100% |

The rank functions were first tested on matrices with known answers: identity 10x10 gives 10 and 10;
diag(5,5) gives 2 and 2; diag(7,1) gives 1.0204 and 1.4576; a rank-1 matrix gives 1 and 1
(columns: stable rank, effective rank).

### 4. Findings

- The measurement pipeline works on real weights: stable ranks of conv2, conv3 and fc1 are within
  2% of the random-matrix prediction, fc2 within 9%.
- conv1 is 19% above prediction for seed 200. It is the smallest matrix, where the asymptotic formula
  is least accurate (finite-size effects tend to push stable rank up) and one seed fluctuates by a few
  percent. Check: stable rank of conv1 averaged over seeds 200-209 = 10.91.
- **Ceiling effect.** The effective rank of W starts at 94-100% of its maximum, so training can raise
  it by at most a few percent. The effective rank of the update dW = W - W0 starts at zero change and has
  the full range available, so dW is the more informative quantity for H2. (This was in the plan and is
  now supported by data.)
- **Scale differences.** conv1 weights start about 12x larger than fc1 weights, so equal absolute
  movement means very different things in different layers. H1 therefore uses distance relative to
  ||W0||_F.

### 5. What I learned (concepts, in my own words)

**Parameters of a conv layer.** One filter looks at all input channels at once, so it holds
in x k x k weights plus one bias; a layer has one filter per output channel. The image height and width
never appear, because the same filter slides over the whole image (weight sharing). A linear layer has
a separate weight for every input-output pair, so it scales as in x out. That is why fc1 dominates the
parameter count. In the matrix view of a conv layer, each row is one flattened filter.

**Choices versus forced values.** Free design choices: number of filters, kernel size, padding, hidden
width. Forced: 3 input channels (RGB), each layer's input is the previous output, fc1's input equals the
flattened size, the last output is 10 (classes).

**Output size.** floor((H + 2*padding - kernel) / stride) + 1. With kernel 3, padding 1, stride 1 the size
is unchanged, so only the 2x2 pools shrink the image (32 -> 16 -> 8 -> 4).

**Singular values.** Any matrix W rotates, then stretches along perpendicular axes, then rotates again.
The stretch factors s1 >= s2 >= ... are its singular values, and the ordered list is its spectrum. They
describe how strongly the layer uses each of its independent directions; a tiny value means that
direction is nearly ignored. The squared Frobenius norm of W equals the sum of the squared singular
values: the layer's total "energy", divided among directions by the spectrum.

**Stable rank** = ||W||_F^2 / s1^2: how many times bigger the total energy is than the energy of the
single strongest direction. It is 1 when one direction holds everything and r when r directions share it
equally. It is dominated by the top singular value and ignores the shape of the tail.

**Effective rank** = exp(entropy of p_i), with p_i = s_i / sum of s: treat the normalised singular values
as a distribution; the exponential of its entropy is the number of equally important directions. It looks
at the whole spectrum, so it is more sensitive to the tail. Example, diag(7,1): stable rank 1.02,
effective rank 1.46. I report both so that the result does not hinge on one definition.

**Predict, then measure.** For a random m x n matrix, the largest singular value is about
sigma*(sqrt m + sqrt n) and the squared Frobenius norm about m*n*sigma^2, so stable rank is about
m*n / (sqrt m + sqrt n)^2 and does not depend on the weight scale. Matching the prediction is evidence
that both the code and my understanding are right; a mismatch would point to a bug or a gap in my
understanding.

**detach versus clone.** detach() gives a tensor that shares memory with the original (it follows it);
clone() makes an independent copy. A snapshot of W0 must be a clone, or it would change as the model
trains and the distance from initialisation would always read zero.

**Seeds.** The seed must be set before the model is built, because that is when the initial weights are
drawn. Same seed gives identical W0 on any session.

### 6. Problems and fixes

- **Bugs found while writing the model:** nn.Flatten used where nn.Linear was meant (it has no weights,
  and the parameter count would have shown only 6 entries instead of 10); padding passed positionally into
  the stride slot of Conv2d; pool size 3 instead of 2; a ReLU on the output layer; hard-coded 4096 and 10
  instead of values derived from the constructor arguments.
- **A bug in `matrix_view`:** `w.shape[0, -1]` (misplaced bracket) instead of `w.reshape(w.shape[0], -1)`.
- **My first snapshot test failed although the function was correct.** It checked
  (weights + 1.0) - 1.0 == original with exact equality, but float32 rounding makes that false. Fixed by
  comparing with an independent copy made before the change. Lesson: do not use exact equality on the
  result of floating-point arithmetic; compare to an untouched reference or use allclose.
- **`rank` functions:** `log` and `exp` were undefined (needed torch.log / torch.exp), there was no guard
  against log(0), and Python's built-in `sum` was used on a tensor.

**Phase 3 gate: passed.** Next: Phase 4, the training loop with instrumentation (gradient norms,
distance from W0, path length, loss milestones).