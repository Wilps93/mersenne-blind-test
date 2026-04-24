# mersenne-blind-test

A blind comparative test of 7 non-standard approaches to predicting Mersenne prime candidates `Mp = 2^p − 1`, plus an ensemble and an honest Lucas-Lehmer baseline.

All 52 known Mersenne prime exponents (up to p = 136,279,841) serve as ground truth labels. Each approach is evaluated on all primes `p ∈ [2, p_max]` with metrics: **AUC-ROC**, **Average Precision**, **Precision@K**, **Recall@P=0.95**, and speed vs. baseline LLT.

---

## Project Structure

```
mersenne-blind-test/
├── requirements.txt
├── data/known_mersenne_exponents.txt   # 52 known exponents, one per line
├── approaches/
│   ├── mirror_resonance.py             # Approach #1
│   ├── log_step.py                     # Approach #2
│   ├── digital_xray.py                 # Approach #3  (OOF, LightGBM/GBM)
│   ├── quantum_tunneling.py            # Approach #4
│   ├── zeta_voids.py                   # Approach #5
│   ├── binary_crystal.py               # Approach #6  (OOF, MLP)
│   ├── numerical_interference.py       # Approach #7
│   └── ensemble.py                     # Stacking ensemble
├── baseline/
│   └── baseline_llt.py                 # Deterministic Lucas-Lehmer Test
├── blind_test/
│   ├── runner.py                       # Main pipeline entrypoint
│   └── metrics.py                      # AUC, AP, P@K, plots
├── results/                            # Output CSVs and PNG plots
└── tests/test_smoke.py                 # Smoke tests (pytest)
```

---

## Approaches

### #1 — Mirror Resonance (`mirror_resonance.py`)
Computes the Lucas-Lehmer sequence `s_k mod Mp` for `k = 0..min(√p, 200)` steps.
Score = normalised bit-level correlation between `s_k` and `s_{K-1-k}` (Hamming distance of symmetric pairs). Low Hamming distance → high score.

### #2 — Log Step (`log_step.py`)
Computes `ω^(2^k) mod Mp` in the ring `Z[√3]/Mp` on a logarithmic grid (`ω = 2 + √3`).
Score = smoothness of transitions between log-steps. Expected AUC ≈ 0.5 (near-random baseline).

### #3 — Digital X-Ray (`digital_xray.py`)
Feature vector: `[Mp mod q_i for q_i in first 1000 primes]` + 19 trial-factor flags (`q = 2kp+1`).
Model: **LightGBM** 5-fold OOF (falls back to `GradientBoostingClassifier` if LightGBM unavailable).
Out-of-fold scores are cached and reused by `score(p)`.

### #4 — Quantum Tunneling (`quantum_tunneling.py`)
Partial LLT on `min(p-2, 50)` steps.
Score = average "closeness to 0" of intermediate values `s_k mod Mp` (normalised distance to 0 or Mp).

### #5 — Zeta Voids (`zeta_voids.py`)
Lenstra-Pomerance-Wagstaff (LPW) prior `≈ e^γ · log₂(p) / p` scaled by a local correction based on distance from `log(p)` to the nearest Riemann zeta zero (first 100 zeros via `mpmath`). Falls back to prior-only if `mpmath` is unavailable.

### #6 — Binary Crystal (`binary_crystal.py`)
Builds a bit matrix `B[k][j]` from the LLT sequence for `k = 0..min(√p, 64)` rows and first `min(p, 256)` bits.
Features: density, row autocorrelation, column std, 2D-FFT top-10 magnitudes.
Model: **MLPClassifier** (64→32) with 5-fold OOF CV.

### #7 — Numerical Interference (`numerical_interference.py`)
Runs two LLT chains with starting values `s₀ ∈ {4, 10}` (fallback `52` for tiny Mp) for `min(√p, 200)` steps.
Score = synchrony of chains measured as 1 − normalised average bit-length difference.

### Ensemble (`ensemble.py`)
Stacks OOF scores from all 7 approaches as features.
Meta-learner: **LightGBM** (falls back to `LogisticRegression`) with 5-fold OOF CV.

### Baseline — Honest LLT (`baseline/baseline_llt.py`)
Deterministic Lucas-Lehmer test. Only runs for `p ≤ 5000` (returns `0.5` for larger p to keep CI fast). Used for timing comparisons.

---

## Graceful Fallbacks

| Dependency | Primary | Fallback |
|---|---|---|
| `gmpy2` | Fast modular arithmetic | Pure Python `int` |
| `lightgbm` | LGBMClassifier | `GradientBoostingClassifier` (sklearn) |
| `mpmath` | Riemann zeta zeros | Correction factor = 1.0 (prior only) |

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
pip install pytest black
```

### Run smoke tests

```bash
pytest tests/test_smoke.py -v
```

### Run the full blind test

```bash
python -m blind_test.runner --p_max 25000 --output results/ --n_jobs 4
```

This saves:
- `results/scores.csv` — per-exponent scores for all approaches
- `results/metrics.csv` — AUC, AP, P@K, Recall@P=0.95, timing
- `results/roc_curves.png` — ROC curves
- `results/pr_curves.png` — Precision-Recall curves

### Quick run (CI)

```bash
python -m blind_test.runner --p_max 500 --output results_ci/ --n_jobs 2
```

---

## CI

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push/PR:
1. Install dependencies
2. `black --check .` (PEP 8 formatting)
3. `pytest tests/test_smoke.py -v --timeout=120`
4. Quick run with `p_max=500`

---

## Data

`data/known_mersenne_exponents.txt` contains all 52 known Mersenne prime exponents (as of M136279841), one per line. These are used as positive labels; all other primes in `[2, p_max]` are negative.
