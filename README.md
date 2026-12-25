# Decoupled Looped Latent Reasoner (`DLLR`) — Viability Test Suite

This archive contains the modular, production-ready PyTorch implementation of the **DLLR (`1A + 2A + 3A/3B`)** architecture and its three staged viability tests:

1. **Phase 0 (`tests/phase0_shortcut_sanity.py`)**: $n=100$ planted-shortcut sanity check comparing a baseline textbook Translator (`T_base`) against a `1A + 3A` balanced counterfactual-patching Translator (`T_3A`).
2. **Phase 1A (`tests/phase1_looped_graph.py`)**: $n=512$ variable-depth graph reachability benchmark with a factored $P_\psi \cdot R_\phi$ looped Reasoner, 1A Riemannian contraction loss on $P_\psi$, and 3B Banach contraction halting.
3. **Phase 1B (`tests/phase1_deq_grad_check.py`)**: 2A Deep Equilibrium (DEQ) GMRES implicit adjoint verification against exact checkpointed BPTT ($K=80$).

---

## Step-by-Step Setup & Execution

### Step 1: Extract and Create a Virtual Environment
```bash
unzip dllr_viability_suite.zip -d dllr_viability_suite
cd dllr_viability_suite

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(If you have an NVIDIA GPU, install the CUDA-enabled PyTorch wheel matching your driver from https://pytorch.org/get-started/locally/.)*

---

### Step 2: Run the Full Viability Suite (Recommended)
To run all three tests sequentially with a consolidated PASS/FAIL summary:
```bash
python run_all_viability_tests.py
```
Optional flags:
* `--device cpu` or `--device cuda` (defaults to auto-detect)
* `--seed 42`

---

### Step 3: Run Individual Viability Tests Manually

#### Test 1 — Phase 0: Planted-Shortcut Sanity Check (`1A + 3A`)
```bash
python -m tests.phase0_shortcut_sanity --seed 42
```
* **What it tests:** Whether a Translator reading only gauge-invariant 1A balanced Gramian features $(\zeta, \Sigma)$ and trained with the 3A counterfactual patching score ($\Gamma = \log A - \log A_0$) detects a hidden shortcut in a frozen Reasoner, while a baseline Translator confabulates.
* **Pass Gate:**
  * `R_target` uses the shortcut (Normal Acc > 90%, Shortcut-Inverted Acc < 15%).
  * `T_base` confabulates (True Rule > 90%).
  * `T_3A` identifies the shortcut (Planted Shortcut > 80%).

#### Test 2 — Phase 1A: Factored Looped Reasoner + Banach Halting (`P_psi * R_phi` + `1A` + `3B`)
```bash
python -m tests.phase1_looped_graph --seed 42 --steps 300
```
* **What it tests:** Whether splitting the looped block into a Logic Residual ($R_\phi$) and Invertible Preconditioner ($P_\psi$) allows 1A Riemannian contraction ($\sigma_{\max} \le \rho$) to stabilize deep loops and enable 3B Banach adaptive halting without smearing task accuracy.
* **Pass Gate:**
  * Final `sigma_max` contracts near `rho_target` (0.88).
  * In-distribution accuracy > 90% with 3B Banach convergence rate > 80%.

#### Test 3 — Phase 1B: 2A DEQ GMRES Implicit Adjoint vs. Checkpointed BPTT
```bash
python -m tests.phase1_deq_grad_check --seed 42 --k-max 80
```
* **What it tests:** Whether 1-step DEQ implicit differentiation via batched GMRES reproduces exact 80-step checkpointed BPTT gradients for $R_\phi$, and confirms that $P_\psi$ has near-zero terminal sensitivity at the fixed point.
* **Pass Gate:**
  * `R_phi` gradient cosine similarity > `0.98`.
  * GMRES relative linear residual < `1e-3`.

---

## Directory Layout
```text
dllr_viability_suite/
├── README.md
├── requirements.txt
├── run_all_viability_tests.py
├── dllr/
│   ├── __init__.py
│   ├── benchmarks.py          # XOR shortcut & variable-depth graph reachability
│   ├── core.py                # Factored P_psi * R_phi, 1A contraction, 2A DEQ, 3B halting
│   └── gramians.py            # Exact 1A balanced Gramian modes (torch.func jvp/vjp)
└── tests/
    ├── __init__.py
    ├── phase0_shortcut_sanity.py
    ├── phase1_looped_graph.py
    └── phase1_deq_grad_check.py
```
