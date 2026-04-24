"""Approach #5: Zeta Voids Scaling.

Lenstra-Pomerance-Wagstaff prior + local correction via distance to
nearest Riemann zeta zeros (first ~100).
"""

import math

try:
    import mpmath

    _HAS_MPMATH = True
except ImportError:
    _HAS_MPMATH = False

_EULER_GAMMA = 0.5772156649015328
_ZETA_ZEROS: list | None = None


def _get_zeta_zeros(n: int = 100) -> list:
    global _ZETA_ZEROS
    if _ZETA_ZEROS is not None:
        return _ZETA_ZEROS
    if not _HAS_MPMATH:
        _ZETA_ZEROS = []
        return _ZETA_ZEROS
    zeros = []
    for k in range(1, n + 1):
        try:
            z = mpmath.zetazero(k)
            zeros.append(float(z.imag))
        except Exception:
            break
    _ZETA_ZEROS = zeros
    return _ZETA_ZEROS


def _lpw_prior(p: int) -> float:
    """Lenstra-Pomerance-Wagstaff heuristic probability."""
    if p <= 1:
        return 0.0
    return math.exp(_EULER_GAMMA) * math.log2(p) / p


def _zeta_correction(p: int) -> float:
    """Local correction based on distance to nearest zeta zeros."""
    zeros = _get_zeta_zeros(100)
    if not zeros:
        return 1.0
    lp = math.log(p) if p > 1 else 0.0
    dists = [abs(lp - z) for z in zeros]
    min_dist = min(dists) if dists else 1.0
    # Close to a zeta zero → slightly higher score (heuristic)
    correction = math.exp(-min_dist * 0.1)
    return correction


def score(p: int) -> float:
    """Return a score in [0, 1] for Mersenne exponent p."""
    prior = _lpw_prior(p)
    correction = _zeta_correction(p)
    raw = prior * correction
    # Normalise: LPW is tiny for large p; scale to [0, 1] approximately
    # Use log-scale normalisation
    if raw <= 0:
        return 0.0
    log_raw = math.log(raw + 1e-300)
    # Range heuristic: for p in [2, 25000], log_raw is in roughly [-15, -4]
    lo, hi = -15.0, -4.0
    normalised = (log_raw - lo) / (hi - lo)
    return float(max(0.0, min(1.0, normalised)))
