# SPEC — SIGReg / LeJEPA-lite

Technical specification of the SIGReg loss and the LeJEPA-lite demo, written from
the primary sources below. The goal is fidelity to the published method; every
point where the paper text and the authors' reference code diverge is recorded
explicitly in §6 rather than papered over.

Primary sources:
- Paper: Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv:2511.08544 (v3). SIGReg definition, Lemma 3 (Cramér–Wold), Epps–Pulley statistic, Theorem 4 gradient bound, LeJEPA loss.
- Reference repo: github.com/rbalestr-lab/lejepa — `lejepa/univariate/epps_pulley.py` (`EppsPulley`), `lejepa/multivariate/slicing.py` (`SlicingUnivariateTest`), `lejepa/univariate/base.py`, `MINIMAL.md`, `tests/test_epps_pulley.py`. Used only to read the published method; no code reproduced (see NOTICE).

---

## 1. What SIGReg is

SIGReg = **Sketched Isotropic Gaussian Regularization**. It is a loss that pushes a batch of
embedding vectors `z = f_θ(x) ∈ ℝ^d` to be distributed as a **standard isotropic Gaussian
`N(0, I_d)`** — zero mean, identity covariance, Gaussian marginals in every direction.

Why that target: the paper (§3.1–3.2) proves the isotropic Gaussian is the embedding distribution
that minimizes worst-case downstream prediction risk. Enforcing it prevents representation collapse
(it forbids low-rank / degenerate embeddings) while spreading information equally across all directions.

SIGReg is the *only* term in LeJEPA that prevents collapse — there is **no** stop-gradient, no
teacher/student, no whitening/EMA, no covariance schedulers.

---

## 2. The core trick: sliced testing via Cramér–Wold

Directly testing "is this d-dimensional sample isotropic Gaussian?" is expensive and high-variance.
SIGReg reduces it to many **1-D** tests using:

**Lemma 3 (Hyperspherical Cramér–Wold).** For ℝ^d random vectors X, Y:
`⟨u, X⟩ =_d ⟨u, Y⟩ for all u ∈ S^{d-1}  ⟺  X =_d Y`.

In words: two distributions are equal iff *all* their 1-D projections are equal. So to check
`Z =_d N(0, I_d)`, it suffices that **every** unit-direction projection `aᵀZ` is distributed as
`N(0, 1)` (a projection of an isotropic unit-covariance Gaussian onto a unit vector is `N(0,1)`).

Practical estimator — sample `K` directions instead of all of S^{d-1}:

```
SIGReg_T(A, {z_n}) = (1/|A|) · Σ_{a ∈ A}  T( { aᵀ z_n }_{n=1..N} )
```

- `A` = set of `K` random unit directions, each `a ∈ ℝ^d`, `‖a‖₂ = 1`.
- Directions are sampled **uniformly on the sphere** `S^{d-1}` (sample `a ~ N(0, I_d)`, then
  normalize `a ← a / ‖a‖₂`). Uniform sampling gives unbiased, equal coverage of all directions.
- Directions are **re-sampled fresh every minibatch / forward call** (not fixed). The paper reports
  this stochastic resampling gives "significant coverage boost for free" vs. a fixed projection set.
- `T(·)` = a univariate goodness-of-fit-to-`N(0,1)` test statistic (§3).

Reference impl (`slicing.py`): builds `A` of shape `(d, K)`, projects `x @ A` → `(N, K)`, applies the
univariate test column-wise → `(K,)`, then reduces by **mean** over slices.

---

## 3. The per-slice statistic: Epps–Pulley (characteristic-function distance)

For one projected 1-D sample `{w_j}_{j=1..N}` (`w_j = aᵀz_j`), the univariate test is the
**Epps–Pulley** statistic, which compares the sample's *empirical characteristic function* (ECF) to
the CF of `N(0,1)` in the L²(weighted) sense:

```
T = N · ∫_{-∞}^{∞} | φ̂(t) − φ(t) |² · w(t) dt
```

- Empirical CF:  `φ̂(t) = (1/N) Σ_j e^{i t w_j} = (1/N) Σ_j [cos(t w_j) + i·sin(t w_j)]`.
- Target CF (standard normal, purely real):  `φ(t) = e^{−t²/2}`.
- Weight function:  `w(t) = e^{−t²/2}` (Gaussian window; keeps the integral finite and emphasizes
  low frequencies). Note: the window and the target CF are the *same* function `e^{−t²/2}` here, but
  they play two distinct roles.
- `N` scaling makes it a proper test statistic (grows with sample size under the alternative).

The integrand expands to a real quantity:
```
|φ̂(t) − φ(t)|² = ( mean_j cos(t w_j) − e^{−t²/2} )²  +  ( mean_j sin(t w_j) )²
```
This is zero exactly when the projected sample's first two moments and Gaussian shape match `N(0,1)`:
the cosine term penalizes wrong even moments / variance / location-spread, the sine term penalizes
asymmetry (nonzero odd structure, e.g. a shifted mean).

### Discretization (the fast reference form, from `epps_pulley.py` / `MINIMAL.md`)

The integral is computed by **trapezoidal quadrature**, exploiting that the integrand is **even in t**:
integrate over `[0, t_max]` and double, instead of `[−t_max, t_max]`.

```
t      = linspace(0, t_max, K_knots)            # quadrature knots, includes 0
dt     = t_max / (K_knots − 1)
quad   = full(K_knots, 2·dt);  quad[0] = quad[-1] = dt   # trapezoid weights, ×2 for the symmetric half
window = exp(−t²/2)                              # = w(t) = φ(t)
weights = quad · window                          # precomputed buffer

err     = (cos(t·w).mean_over_samples − window)² + sin(t·w).mean_over_samples²   # per knot
T       = (err · weights).sum()  ·  N            # dot over knots, scaled by N
```

Reference defaults: `t_max = 3`, `K_knots = 17` (must be odd). The final SIGReg loss is `T` averaged
over the `K` slices. (See §6 for the paper-vs-code default discrepancy.)

### Stability (Theorem 4)

The paper bounds the per-sample gradient: `|∂EP(a)/∂z_i| ≤ 4σ²/N`. Bounded gradients are why LeJEPA
trains stably in bf16 with no gradient clipping and no schedulers.

---

## 4. The single hyperparameter: λ

LeJEPA = JEPA **prediction loss** + **SIGReg**, combined by one scalar `λ ∈ [0, 1]`:

```
L_LeJEPA = λ · SIGReg({z})  +  (1 − λ) · L_pred
```

- `L_pred` (prediction / invariance): embeddings of different augmented **views** of the same image
  should agree. The reference `MINIMAL.md` uses a view-invariance form:
  `inv = (proj.mean(over views) − proj)².mean()` over `V` DINO-style multi-crop views.
- `λ` is described as LeJEPA's **single hyperparameter**. The other knobs (`K` slices, `K_knots`,
  `t_max`) are presented as robust constants, not things you tune per dataset.

**Design decision (`/jepa_science` package):** `sigreg_loss(...)` / `SIGReg` return **only the
SIGReg statistic** (no λ, no prediction loss) — λ and the JEPA term live in `/lejepa_lite`. This keeps
`/jepa_science` a clean standalone primitive with no LeJEPA dependency (see §6.4).

---

## 5. API & numerics

```python
# /jepa_science
def sigreg_loss(
    embeddings: Tensor,        # (N, d) or (..., N, d)
    num_slices: int = 1024,
    n_knots: int = 17,         # odd
    t_max: float = 3.0,
    generator: torch.Generator | None = None,  # for reproducible directions
) -> Tensor:                   # scalar
    ...

class SIGReg(nn.Module):       # same math, buffers precomputed, configurable in __init__
    ...
```

- Pure PyTorch; deps limited to `torch`, `numpy` (`einops` only if it genuinely simplifies — likely not).
- CPU-runnable; no `.cuda()` hardcoding (the reference `MINIMAL.md` hardcodes `device="cuda"` in its
  inlined SIGReg — we will **not**; we infer device from `embeddings`).
- Every nontrivial function carries a one-line comment tying it to a paper section / this spec.

---

## 6. Design decisions and fidelity divergences

Where the paper text and the reference code disagree, the choices below favor the
*runnable* reference numerics and record the divergence. The same divergences are
summarized in the README "Fidelity notes" table.

**6.1 — Default hyperparameters.** The paper text and reference code differ:

| knob          | paper (HTML)     | repo `EppsPulley` default | repo `MINIMAL.md` SIGReg |
|---------------|------------------|---------------------------|--------------------------|
| `λ`           | 0.05             | —                         | 0.02                     |
| num slices `K`| 1024             | — (caller passes)         | 256                      |
| integration   | `[-5, 5]`        | `[0, 3]` doubled (=±3)    | `[0, 3]` doubled (=±3)   |
| knots         | 17               | 17                        | 17                       |

Decision: use the **fast reference-code** form (`t_max=3`, symmetric-doubled trapezoid, 17 knots), which
is what actually runs; default `num_slices=1024` (paper); use `λ=0.05` (paper) in the demo.

**6.2 — Golden value.** No single official "golden" SIGReg constant is published — the reference tests
assert *ordering/threshold* properties (for `N(0,1)` the per-column Epps–Pulley statistic is small;
non-Gaussian samples score higher), not one exact number. Correctness is therefore established by
(a) those threshold/ordering properties, and (b) a golden value computed under a fixed seed and verified
against the closed-form integrand (and a high-accuracy `scipy.quad` reference), pinned as a regression guard.

**6.3 — Dataset.** `/lejepa_lite` targets **CIFAR-10** (free-Colab friendly, torchvision built-in) with a
small CNN encoder. The reference demo used Imagenette + ViT-small, so this is not a benchmark-parity claim.

**6.4 — Loss scope.** `/jepa_science` returns the SIGReg statistic only; λ and the prediction loss live in
`/lejepa_lite`, keeping the primitive free of any LeJEPA dependency.

**6.5 — Internal standardization.** SIGReg does **not** center/normalize embeddings internally; the test
plus bounded gradients drive mean→0 and cov→I. This is a deliberate correctness point: SIGReg is only
minimized when the covariance is *actually* identity, not merely full-rank, so hidden normalization would
mask collapse.

**6.6 — Stochastic slices vs. determinism.** Directions are re-sampled every call, so the loss is
stochastic by default; an optional `generator` argument makes a call reproducible (e.g. for tests).

---

## 7. Scope (v1)

Image SSL only: no domain variants, no non-image modalities, and a single-process CPU/GPU path (no
distributed/DDP) — the reference's `all_reduce` hooks are noted but not implemented.
