"""Approach #1: Mirror Resonance.

Lucas-Lehmer sequence s_k mod Mp for k=0..min(sqrt(p), 200).
Score = normalised bit-level correlation between s_k and s_{K-1-k}.
"""

import math

try:
    import gmpy2

    def _mod(a, m):
        return gmpy2.mpz(a) % gmpy2.mpz(m)

    def _isqrt(n):
        return int(gmpy2.isqrt(n))

except ImportError:

    def _mod(a, m):
        return a % m

    def _isqrt(n):
        return math.isqrt(n)


def _hamming_dist_bits(a: int, b: int, nbits: int) -> int:
    return bin((a ^ b) & ((1 << nbits) - 1)).count("1")


def score(p: int) -> float:
    """Return a score in [0, 1] for Mersenne exponent p."""
    Mp = (1 << p) - 1
    K = min(_isqrt(p), 200)
    if K < 2:
        return 0.5

    # build sequence
    seq = [4]
    for _ in range(K - 1):
        seq.append((_mod(seq[-1] * seq[-1] - 2, Mp)))

    nbits = p
    total = K // 2
    dist_sum = 0
    for i in range(total):
        j = K - 1 - i
        dist_sum += _hamming_dist_bits(int(seq[i]), int(seq[j]), nbits)

    # Average normalised Hamming distance (0 = identical, 1 = all different)
    avg_hamming = dist_sum / (total * nbits) if total > 0 else 0.5
    # Convert to score: low distance → high score (closer to 1 means "more prime-like")
    return 1.0 - avg_hamming
