"""Approach #2: Log Step.

Compute ω^(2^k) mod Mp in Z[√3]/Mp on a logarithmic grid.
Score = smoothness of transitions between log-steps.
Expected AUC ≈ 0.5 (baseline).
"""

import math

try:
    import gmpy2

    def _mpz(x):
        return gmpy2.mpz(x)

except ImportError:

    def _mpz(x):
        return x


def _mul_z3(a, b, c, d, Mp):
    """Multiply (a + b√3)(c + d√3) mod Mp in Z[√3]/Mp."""
    # (ac + 3bd) + (ad + bc)√3
    r = (a * c + 3 * b * d) % Mp
    i = (a * d + b * c) % Mp
    return r, i


def _pow2_z3(a, b, Mp):
    """Compute (a + b√3)^2 mod Mp."""
    return _mul_z3(a, b, a, b, Mp)


def score(p: int) -> float:
    """Return a score in [0, 1] for Mersenne exponent p."""
    Mp = _mpz((1 << p) - 1)
    # ω = 2 + √3, start: (2, 1)
    a, b = _mpz(2), _mpz(1)

    K = min(int(math.log2(p)) + 2, 30) if p > 1 else 2

    values = [(int(a), int(b))]
    for _ in range(K):
        a, b = _pow2_z3(a, b, Mp)
        values.append((int(a), int(b)))

    if len(values) < 2:
        return 0.5

    # Smoothness: normalised change between consecutive values
    deltas = []
    for i in range(1, len(values)):
        da = abs(values[i][0] - values[i - 1][0])
        db = abs(values[i][1] - values[i - 1][1])
        deltas.append((da + db) / (2 * int(Mp) + 1e-9))

    if not deltas:
        return 0.5

    # High smoothness → low variance → score near 0.5 (approach is a near-random baseline)
    mean_d = sum(deltas) / len(deltas)
    # Normalise to [0, 1]
    score_val = 1.0 - min(mean_d * 2, 1.0)
    return float(score_val)
