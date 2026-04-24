"""Blind test runner.

Usage:
    python -m blind_test.runner --p_max 25000 --output results/
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sympy import primerange

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from approaches import (  # noqa: E402
    binary_crystal,
    digital_xray,
    ensemble,
    log_step,
    mirror_resonance,
    numerical_interference,
    quantum_tunneling,
    zeta_voids,
)
from baseline.baseline_llt import timed_score as llt_timed_score  # noqa: E402

DATA_FILE = Path(__file__).parent.parent / "data" / "known_mersenne_exponents.txt"


def load_known_exponents() -> set:
    with open(DATA_FILE) as f:
        return {int(line.strip()) for line in f if line.strip()}


def _score_worker(args: Tuple[str, int]) -> Tuple[str, int, float, float]:
    """Worker function for multiprocessing."""
    approach_name, p = args
    t0 = time.perf_counter()
    try:
        if approach_name == "mirror_resonance":
            s = mirror_resonance.score(p)
        elif approach_name == "log_step":
            s = log_step.score(p)
        elif approach_name == "quantum_tunneling":
            s = quantum_tunneling.score(p)
        elif approach_name == "zeta_voids":
            s = zeta_voids.score(p)
        elif approach_name == "numerical_interference":
            s = numerical_interference.score(p)
        else:
            s = 0.5
    except Exception:
        s = 0.5
    elapsed = time.perf_counter() - t0
    return approach_name, p, s, elapsed


def run_blind_test(
    p_max: int = 25000, output_dir: str = "results/", n_jobs: int = 4
) -> tuple:
    """Run the full blind test and save results.

    Returns:
        Tuple of (scores, labels, primes) where scores is a dict mapping
        approach name to {p: score}, labels is a list of 0/1 ground-truth
        values, and primes is the list of tested prime exponents.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    known = load_known_exponents()
    primes = list(primerange(2, p_max + 1))
    print(f"Testing {len(primes)} primes up to p_max={p_max}")

    # Ground truth labels (revealed only for metric computation)
    labels = [1 if p in known else 0 for p in primes]
    n_positive = sum(labels)
    print(f"Positive class (known Mersenne primes): {n_positive}")

    # --- Approach-specific scores ---
    scores: Dict[str, Dict[int, float]] = {}
    times: Dict[str, float] = {}

    # Approaches 1, 2, 4, 5, 7: parallelisable per-p
    simple_approaches = [
        "mirror_resonance",
        "log_step",
        "quantum_tunneling",
        "zeta_voids",
        "numerical_interference",
    ]

    for approach_name in simple_approaches:
        print(f"  Running approach: {approach_name} ...")
        t0 = time.perf_counter()
        args_list = [(approach_name, p) for p in primes]
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_score_worker, args_list)
        scores[approach_name] = {p: s for _, p, s, _ in results}
        avg_time = np.mean([t for _, _, _, t in results])
        times[approach_name] = float(avg_time)
        print(f"    Done. Avg time/p: {avg_time*1000:.2f} ms")

    # Approach 3: Digital X-Ray (OOF, needs all p at once)
    print("  Running approach: digital_xray ...")
    t0 = time.perf_counter()
    oof3 = digital_xray.fit_and_score(primes, labels)
    scores["digital_xray"] = oof3
    times["digital_xray"] = (time.perf_counter() - t0) / len(primes)

    # Approach 6: Binary Crystal (OOF)
    print("  Running approach: binary_crystal ...")
    t0 = time.perf_counter()
    oof6 = binary_crystal.fit_and_score(primes, labels)
    scores["binary_crystal"] = oof6
    times["binary_crystal"] = (time.perf_counter() - t0) / len(primes)

    # Ensemble
    print("  Running ensemble ...")
    t0 = time.perf_counter()
    scores_dict_for_ensemble = {
        "score_1": scores["mirror_resonance"],
        "score_2": scores["log_step"],
        "score_3": scores["digital_xray"],
        "score_4": scores["quantum_tunneling"],
        "score_5": scores["zeta_voids"],
        "score_6": scores["binary_crystal"],
        "score_7": scores["numerical_interference"],
    }
    ens_scores = ensemble.fit_and_score(primes, labels, scores_dict_for_ensemble)
    scores["ensemble"] = ens_scores
    times["ensemble"] = (time.perf_counter() - t0) / len(primes)

    # Baseline LLT timing (p <= 500 only for speed)
    print("  Timing baseline LLT (p <= 500) ...")
    llt_times = []
    for p in primes:
        if p > 500:
            break
        _, t = llt_timed_score(p)
        llt_times.append(t)
    avg_llt_time = np.mean(llt_times) if llt_times else 1.0

    # Save scores.csv
    score_cols = [
        "score_1",
        "score_2",
        "score_3",
        "score_4",
        "score_5",
        "score_6",
        "score_7",
        "score_ensemble",
    ]
    approach_keys = [
        "mirror_resonance",
        "log_step",
        "digital_xray",
        "quantum_tunneling",
        "zeta_voids",
        "binary_crystal",
        "numerical_interference",
        "ensemble",
    ]
    scores_csv = output_path / "scores.csv"
    with open(scores_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p", "label"] + score_cols)
        for p, label in zip(primes, labels):
            row = [p, label] + [scores[k].get(p, 0.5) for k in approach_keys]
            writer.writerow(row)
    print(f"Saved scores to {scores_csv}")

    # Compute metrics and save
    from blind_test.metrics import compute_metrics, plot_curves, save_metrics

    metrics_rows = []
    approach_display = [
        ("mirror_resonance", "#1 Mirror Resonance"),
        ("log_step", "#2 Log Step"),
        ("digital_xray", "#3 Digital X-Ray"),
        ("quantum_tunneling", "#4 Quantum Tunneling"),
        ("zeta_voids", "#5 Zeta Voids"),
        ("binary_crystal", "#6 Binary Crystal"),
        ("numerical_interference", "#7 Numerical Interference"),
        ("ensemble", "Ensemble"),
    ]
    all_scores_list = []
    for key, display in approach_display:
        sc = [scores[key].get(p, 0.5) for p in primes]
        all_scores_list.append((display, sc))
        m = compute_metrics(
            labels,
            sc,
            k=n_positive,
            avg_llt_time=avg_llt_time,
            approach_time=times.get(key, 0.0),
        )
        m["approach"] = display
        metrics_rows.append(m)

    save_metrics(metrics_rows, output_path / "metrics.csv")
    plot_curves(labels, all_scores_list, output_path)
    print(f"Metrics and plots saved to {output_path}")

    return scores, labels, primes


def main():
    parser = argparse.ArgumentParser(description="Run Mersenne Blind Test")
    parser.add_argument("--p_max", type=int, default=25000)
    parser.add_argument("--output", type=str, default="results/")
    parser.add_argument("--n_jobs", type=int, default=4)
    args = parser.parse_args()
    run_blind_test(p_max=args.p_max, output_dir=args.output, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
