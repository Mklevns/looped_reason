# Engineering Design Doc: Decoupled Looped Latent Reasoner (`DLLR`)

**Status:** Draft v1.0

**Scope:** Architecture, mathematical specification, training pipeline, and phased validation plan for a decoupled, weight-tied looped latent reasoning system (`1A + 2A/2B + 3A/3B` stack).

---

## 1. Executive Overview & Core Invariants

Standard Chain-of-Thought (CoT) models force internal reasoning through discrete human language tokens, creating a severe bandwidth bottleneck and tying compute depth to token generation. `DLLR` separates **raw computation** from **human communication** into two strictly decoupled subsystems:

1. **Core Looped Reasoner ($R$):** A weight-tied dynamical system operating exclusively in continuous latent space ($x_k \in \mathbb{R}^n$, no text vocabulary). It scales test-time compute by iterating until convergence.
2. **Faithfulness-Audited Translator ($T$):** A separate decoder reading gauge-invariant sensitivity features from a frozen copy of $R$ and emitting human-readable explanations, code, or proofs.

### Non-Negotiable Architectural Invariants

* **Strict One-Way Data Flow:** $T$'s generated text is **never** fed back into $R$'s inner loop.
* **Block-Triangular Optimization:** Zero gradients flow from $T$ into $R$ (`stop_gradient`). $R$ is trained solely on task correctness and internal stability; $T$ tracks $R$ offline.
* **No Human-Mediated Selection Leak:** Checkpoints of $R$ are promoted strictly on task/verifier metrics—never on how readable $T$'s explanations look.

---

## 2. System Architecture & Mathematical Specification

### 2.1 Core Looped Reasoner ($R$): The $P_\psi \cdot R_\phi$ Factorization

A monolithic looped block forces a destructive trade-off: enforcing contraction to stabilize deep loops smears out sharp logical branching. `DLLR` resolves this by factoring the update operator into a **Logic Evaluator ($R_\phi$)** and an **Invertible Stepper ($P_\psi$)**:

$$x_{k+1} = G_{\phi,\psi}(x_k, u) = x_k - \alpha \, P_\psi(x_k) \, R_\phi(x_k, u), \quad k = 0, 1, \dots, K$$

* **$R_\phi(x_k, u) \in \mathbb{R}^n$ (Logic / Residual Module):** Defines *what a valid solution is*. Fixed points satisfy $R_\phi(x^*, u) = 0$ regardless of $P_\psi$. Implemented as a pre-norm residual MLP or attention block with smooth activations (`GELU` / `SiLU`) so $J^* = \partial G / \partial x^*$ is well-defined.
* **$P_\psi(x_k) \in \mathbb{R}^{n \times n}$ (Learned Preconditioner / Stepper):** Controls *convergence speed and stability*. Parameterized as a strictly invertible **Diagonal + Low-Rank** operator (via Woodbury identity or positive-definite Cholesky factor) so it cannot introduce spurious fixed points.
* **Input Encoder & Output Head:** $x_0 = E_{\text{in}}(u)$ maps the problem state into $\mathbb{R}^n$; $y = c(x_K)$ maps the converged state to the task output (logits, action, or formal verifier step).

### 2.2 Gauge-Invariant Interface (1A Balanced Gramian Sketching)

Because $R$ has representation symmetry (gauge freedom), feeding raw activations $x_k$ to $T$ breaks whenever $R$ is retrained. Instead, we extract basis-invariant features from a **frozen inference twin** of $R$ over a short sliding window $\tau$:

1. **Controllability Factor ($L_c \in \mathbb{R}^{n \times k}$):** Computed via forward-mode `torch.func.jvp` using a rank-$k$ Gaussian sketch ($k \approx 32\text{–}64$) of input perturbations. Captures directions the prompt can actually excite ($W_c = L_c L_c^\top$).
2. **Observability Factor ($L_o \in \mathbb{R}^{n \times k}$):** Computed via reverse-mode `torch.func.vjp` from the output head. Captures directions that actually change the answer ($W_o = L_o L_o^\top$).
3. **Balanced Projection:** Compute the small $k \times k$ SVD $L_o^\top L_c = P \Sigma Q^\top$ and project the trajectory deviation $\delta x_k = x_k - \bar{x}_k$:

$$\zeta_k = \Sigma^{-1/2} P^\top L_o^\top \delta x_k$$


4. **Translator Input:** $T$ receives $(\zeta_k, \Sigma)$—never raw $x_k$.

### 2.3 Adaptive Halting Controller (3B Banach Contraction Rule)

To prevent easy problems from "overthinking" while letting hard problems run for $100+$ loops, compute the metric-weighted step velocity $d_k = \Vert{}x_{k+1} - x_k\Vert{}_M$ and the local contraction rate $\hat{\rho}_k = \max_{j \in [k-4, k]} (d_j / d_{j-1})$.

**Halt at step $k+1$ if and only if:**


$$\hat{\rho}_k < 1 \quad \text{AND} \quad \frac{\hat{\rho}_k}{1 - \hat{\rho}_k} d_k \le \text{tol}_q \quad \text{AND} \quad \Vert{}R_\phi(x_{k+1}, u)\Vert{} \le \text{tol}_R$$

* **Safety Cap:** Enforce $K_{\max}$ (e.g., 128). If reached without meeting both tolerances, emit a `"non_converged"` flag to $T$ rather than pretending certainty.

### 2.4 Faithfulness-Audited Translator ($T$) & Counterfactual Patching (3A)

To prevent $T$ from acting as a "Press Secretary" (generating plausible post-hoc rationalizations from the prompt $u$ and final answer $Y$), $T$ is trained against a **frozen Auditor ($A$)** and **Baseline Auditor ($A_0$)**:

1. **On-Manifold Intervention:** On the frozen twin of $R$, pick a random step $t$ and inject an exact controllability perturbation $v = L_c \xi$ ($\xi \sim \mathcal{N}(0, I_k)$). Run $R$ forward to get the counterfactual output $y^v$.
2. **Interventional Score ($\Gamma$):** Train $T$'s parameters $\varphi$ to maximize the information gain its explanation $R_{\text{text}}$ provides about $y^v$ beyond $(u, Y)$:

$$\max_\varphi \; \Gamma = \mathbb{E}\Big[\log A(y^v \mid R_{\text{text}}, u, Y, v, t) - \log A_0(y^v \mid u, Y, v, t)\Big]$$


3. **Private-Code Prevention:** $A$ and $A_0$ are grounded on reference mechanisms and **frozen** before training $T$. For natural-language $T$, pass $R_{\text{text}}$ through a neutral paraphraser before scoring by $A$ to destroy steganographic phrasing.
4. **Declared Residual ($\rho$):** Pair $T$ with a lightweight reverse decoder $D(R_{\text{text}})$ to report the unexplained causally active fraction $\rho = \Vert{}x - D(R_{\text{text}})\Vert{}^2_{W_o} / \Vert{}x - \bar{x}\Vert{}^2_{W_o}$ alongside every output.

---

## 3. Training Pipeline & Optimization Dynamics

Because DEQ implicit differentiation gives zero gradient to $P_\psi$ at a fixed point ($R_\phi(x^*) = 0 \implies \partial G / \partial \psi = 0$), training is split into three clean, non-interfering loops:

| Loop | Target Params | Loss Function | Gradient Method |
| --- | --- | --- | --- |
| **1. Logic Loop** | $\phi$ (and $E_{\text{in}}, c$) | $\mathcal{L}_{\text{task}}(c(x^*), y) + \beta \Vert{}R_\phi(x^*, u)\Vert{}^2$ (plus 2B verifier progress if available) | **2A DEQ Implicit Adjoint** via GMRES (20–50 `vjp`s) or **2C Checkpointed BPTT** |
| **2. Stability Loop** | $\psi$ (and diagonal metric $M$) | $L_\psi = \mathbb{E}_k \big[\max(0, \sigma_{\max}(M_{k+1}^{1/2} J_k M_k^{-1/2}) - \rho)^2\big]$ | Power iteration (5–10 `jvp`/`vjp` pairs per sampled step) |
| **3. Translator Loop** | $\varphi$ ($T$ only) | $-\Gamma$ (3A Counterfactual Patching Score) | Standard backprop into $T$ (with $R$ frozen and detached) |

### Horizon-Free Warmup (3A Calibration)

Before switching $\phi$ to pure DEQ implicit differentiation, run a warmup phase with random loop horizons $K \sim \text{LogUniform}(8, 64)$ and checkpointed BPTT. This ensures $R$ actually learns an attracting fixed point before DEQ takes over.

---

## 4. Repository & Module Structure

```text
dllr/
├── core/
│   ├── reasoner.py          # Factored P_psi * R_phi looped block + encoder/head
│   ├── preconditioner.py    # Invertible Diagonal+LowRank P_psi & metric M(x)
│   ├── halting.py           # 3B Banach contraction stopping + K_max guard
│   └── deq_solver.py        # 2A GMRES implicit adjoint + 2C binomial checkpointing
├── interface/
│   ├── gramians.py          # 1A rank-k JVP/VJP balanced modes (zeta, sigma, L_c)
│   └── patching.py          # Exact W_c^{1/2} * xi counterfactual twin rollouts
├── translator/
│   ├── decoder.py           # Translator T reading (zeta, sigma)
│   ├── auditor.py           # Frozen counterfactual auditors A and A0
│   └── e_process.py         # 3C anytime-valid twin-swap statistical audit
├── benchmarks/
│   ├── xor_shortcut.py      # Phase 0: n=100 planted-shortcut sanity check
│   └── graph_reach.py       # Phase 1: Variable-depth graph reachability + shortcut
└── train.py                 # Block-triangular 3-loop trainer + diagnostics

```

---

## 5. Phased Implementation & Validation Roadmap

### Phase 0: Planted-Shortcut Sanity Check ($n = 100$)

* **Goal:** Verify that 1A balanced features + 3A counterfactual patching detect a hidden shortcut when a baseline Translator confabulates.
* **Exit Gate:** `T_base` reports $>95\%$ True Rule (confabulation); `T_3A` reports $>90\%$ Planted Shortcut with zero gradients flowing into $R$.

### Phase 1: Variable-Depth Algorithmic Loop ($n = 512$)

* **Task:** Graph reachability / shortest path on random graphs (diameter $d \in [2, 20]$) with a 95%-correlated 1-step degree heuristic shortcut.
* **Goals:**
1. Validate the $P_\psi \cdot R_\phi$ split and $L_\psi$ contraction loss ($\rho \approx 0.85\text{–}0.92$).
2. Verify **2A DEQ gradients** against exact **2C checkpointed BPTT** on converged batches (cosine similarity $> 0.98$).
3. Confirm **3B Banach halting** adapts $K$ proportionally to graph diameter without drifting at $K = 64$.


* **Exit Gate:** Out-of-distribution depth generalization (trained on $d \le 10$, tested on $d = 20$) + `T_3A` accurately distinguishes multi-hop traversal from 1-step shortcut reliance.

### Phase 2: Scaled Latent Prototype ($n = 2048 \to 8192$)

* **Task:** Verifier-backed formal domain (e.g., SAT/Z3 constraint solving or Lean 4 tactic state evaluation) where 2B dense progress bounds are computable.
* **Goals:**
1. Swap exact `eye_in` Gramians for **rank-$k$ Gaussian sketches** ($k = 64$) with square-root QR stabilization (1C).
2. Introduce **1B Shroff–Keller deflation** fallback when $\hat{\rho}_k \ge 1$ near decision bifurcations.
3. Run **3C Twin-Swap E-Process** as an automated CI faithfulness audit.



---

## 6. Hardware, Memory & Compute Budget

A key advantage of `DLLR` is that scaling test-time reasoning depth $K$ does **not** scale parameter count or VRAM linearly:

| Component ($n = 8192$, `bf16`, batch = 16) | Memory Footprint | Notes |
| --- | --- | --- |
| **Weight-Tied $R_\phi + P_\psi$** (~50–150M params) | ~0.3 GB | Single shared block reused across all $K$ steps |
| **Trajectory States** ($K = 100$ steps) | ~26 MB | Trivial; activation tape is discarded via DEQ / checkpointing |
| **2A DEQ GMRES Krylov Basis** (40 vectors) | ~10 MB | Zero BPTT trajectory storage |
| **1A Rank-$k$ Sketching** ($k = 64$, frozen twin) | ~1–2 GB peak | Computed offline during Translator loop; zero inference cost |
| **Translator $T$ + Frozen Auditors $A, A_0$** | ~4–12 GB | Depends on whether $T$ is a small head or a 1B–3B LM decoder |

*Total training footprint fits comfortably within **24–32 GB VRAM** (e.g., dual 16 GB GPUs with $R$ + twin on GPU 0 and $T$ + Auditors on GPU 1).*

---

## 7. Risk Register & Mitigations

| Risk / Failure Mode | Early Detection Signal | Concrete Mitigation |
| --- | --- | --- |
| **Gramian Blowup ($\hat{\rho}_k \ge 1$)** | Exponential spike in `vjp` norm or `NaN` in SVD | Enforce $L_\psi$ on $P_\psi$; use 1C QR-discounted Gramians; switch to 1B deflation at folds. |
| **DEQ Gradient Bias** | Cosine similarity $< 0.95$ vs. checkpointed BPTT | Tighten 3B `tol_q` below $(1-\rho)^2 \times \text{target\_err}$; add 3A horizon-free warmup. |
| **Singular Value Crossing (1A)** | Small gap $\sigma_i - \sigma_{i+1}$ causing $T$ label flips | Feed subspace projections rather than individual ordered eigenvectors; flag small gaps. |
| **Private Code / Steganography (3A)** | $\Gamma$ spikes while human/held-out auditor accuracy drops | Freeze $A$; insert a neutral paraphraser between $T$ and $A$; run 3C twin-swap audit. |
| **Bifurcation Blindness** | $\hat{\rho}_k \to 1$ right at hard logical branches | Have $T$ explicitly emit `"near decision boundary, low confidence"` + 3B residual $\rho$. |
