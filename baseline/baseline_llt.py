"""Baseline: deterministic Lucas-Lehmer Test.

Uses gmpy2 for fast modular arithmetic (fallback: sympy/plain Python).
Only runs for p <= 5000 to keep CI fast.
"""

from __future__ import annotations

import time

try:
    import gmpy2

    def _mpz(x):
        return gmpy2.mpz(x)

    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

    def _mpz(x):
        return x


def lucas_lehmer(p: int) -> bool:
    """Return True iff Mp = 2^p - 1 is prime (Lucas-Lehmer test)."""
    if p == 2:
        return True
    Mp = _mpz((1 << p) - 1)
    s = _mpz(4)
    for _ in range(p - 2):
        s = (s * s - _mpz(2)) % Mp
    return int(s) == 0


def score(p: int) -> float:
    """Return 1.0 if Lucas-Lehmer says prime, else 0.0. Only for p <= 5000."""
    if p > 5000:
        return 0.5  # unknown / not computed
    return 1.0 if lucas_lehmer(p) else 0.0


def timed_score(p: int):
    """Return (score, elapsed_seconds)."""
    t0 = time.perf_counter()
    s = score(p)
    return s, time.perf_counter() - t0
