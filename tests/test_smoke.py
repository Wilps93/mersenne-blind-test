"""Smoke tests for all approaches."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

SMALL_MERSENNE_PRIMES = [2, 3, 5, 7, 13, 17, 19, 31]
SMALL_COMPOSITES = [11, 23, 29, 37, 41, 43]


def test_mirror_resonance_returns_score():
    from approaches.mirror_resonance import score

    for p in SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES:
        s = score(p)
        assert 0.0 <= s <= 1.0, f"mirror_resonance: p={p} score={s} out of [0,1]"


def test_log_step_returns_score():
    from approaches.log_step import score

    for p in SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES:
        s = score(p)
        assert 0.0 <= s <= 1.0, f"log_step: p={p} score={s} out of [0,1]"


def test_quantum_tunneling_returns_score():
    from approaches.quantum_tunneling import score

    for p in SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES:
        s = score(p)
        assert 0.0 <= s <= 1.0, f"quantum_tunneling: p={p} score={s} out of [0,1]"


def test_zeta_voids_returns_score():
    from approaches.zeta_voids import score

    for p in SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES:
        s = score(p)
        assert 0.0 <= s <= 1.0, f"zeta_voids: p={p} score={s} out of [0,1]"


def test_numerical_interference_returns_score():
    from approaches.numerical_interference import score

    for p in SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES:
        s = score(p)
        assert 0.0 <= s <= 1.0, f"numerical_interference: p={p} score={s} out of [0,1]"


def test_digital_xray_fit_and_score():
    from approaches.digital_xray import fit_and_score

    ps = SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES
    labels = [1] * len(SMALL_MERSENNE_PRIMES) + [0] * len(SMALL_COMPOSITES)
    result = fit_and_score(ps, labels)
    assert set(result.keys()) == set(ps)
    for p, s in result.items():
        assert 0.0 <= s <= 1.0, f"digital_xray: p={p} score={s} out of [0,1]"


def test_binary_crystal_fit_and_score():
    from approaches.binary_crystal import fit_and_score

    ps = SMALL_MERSENNE_PRIMES + SMALL_COMPOSITES
    labels = [1] * len(SMALL_MERSENNE_PRIMES) + [0] * len(SMALL_COMPOSITES)
    result = fit_and_score(ps, labels)
    assert set(result.keys()) == set(ps)
    for p, s in result.items():
        assert 0.0 <= s <= 1.0, f"binary_crystal: p={p} score={s} out of [0,1]"


def test_baseline_llt():
    from baseline.baseline_llt import lucas_lehmer

    for p in SMALL_MERSENNE_PRIMES:
        assert lucas_lehmer(p), f"LLT should return True for known prime p={p}"
    for p in SMALL_COMPOSITES:
        assert not lucas_lehmer(p), f"LLT should return False for composite p={p}"


def test_runner_small():
    """Quick smoke test of the full runner pipeline with p_max=50."""
    import tempfile

    from blind_test.runner import run_blind_test

    with tempfile.TemporaryDirectory() as tmpdir:
        scores, labels, primes = run_blind_test(p_max=50, output_dir=tmpdir, n_jobs=1)
        assert len(primes) > 0
        assert "mirror_resonance" in scores
        assert "ensemble" in scores
