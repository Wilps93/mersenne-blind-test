"""Approach #4: Quantum Tunneling (classical heuristic).

Partial LLT on min(p-2, 50) steps.
Score = measure of how close intermediate s_k are to 0 (mod Mp).
"""

import math

try:
    import gmpy2

    def _mpz(x):
        return gmpy2.mpz(x)

    def _mod(a, m):
        return a % m

except ImportError:

    def _mpz(x):
        return x

    def _mod(a, m):
        return a % m


def score(p: int) -> float:
    """Return a score in [0, 1] for Mersenne exponent p."""
    Mp = _mpz((1 << p) - 1)
    steps = min(p - 2, 50)
    if steps <= 0:
        return 0.5

    s = _mpz(4)
    Mp_int = int(Mp)
    half = Mp_int >> 1  # noqa: F841

    closeness_sum = 0.0
    for _ in range(steps):
        s = (s * s - _mpz(2)) % Mp
        v = int(s)
        # Distance to 0 or Mp: normalised to [0, 1]
        dist_to_zero = min(v, Mp_int - v) / (Mp_int + 1e-9)
        closeness_sum += 1.0 - dist_to_zero  # high if close to 0

    avg_closeness = closeness_sum / steps
    return float(avg_closeness)
