"""Approach #7: Numerical Interference.

Two LLT chains with s_0 ∈ {4, 10} (fallback 52).
Score = synchrony of chains (normalised bit-length difference).
"""

import math

try:
    import gmpy2

    def _mpz(x):
        return gmpy2.mpz(x)

    def _isqrt(n):
        return int(gmpy2.isqrt(n))

except ImportError:

    def _mpz(x):
        return x

    def _isqrt(n):
        return math.isqrt(n)


def _chain(s0: int, p: int, steps: int):
    Mp = _mpz((1 << p) - 1)
    s = _mpz(s0)
    vals = [int(s)]
    for _ in range(steps):
        s = (s * s - _mpz(2)) % Mp
        vals.append(int(s))
    return vals


def score(p: int) -> float:
    """Return a score in [0, 1] for Mersenne exponent p."""
    Mp_int = (1 << p) - 1
    steps = min(_isqrt(p), 200)

    s0_a = 4
    s0_b = 10 if Mp_int >= 10 else 52

    chain_a = _chain(s0_a, p, steps)
    chain_b = _chain(s0_b, p, steps)

    # Synchrony: compare bit lengths at each step
    diffs = []
    for a, b in zip(chain_a, chain_b):
        la = a.bit_length() if a > 0 else 0
        lb = b.bit_length() if b > 0 else 0
        max_bits = p
        diffs.append(abs(la - lb) / (max_bits + 1e-9))

    if not diffs:
        return 0.5

    avg_diff = sum(diffs) / len(diffs)
    # Low diff = synchronised = score near 1
    return float(1.0 - min(avg_diff, 1.0))
