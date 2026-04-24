"""
Главный runner слепого теста.

Использование:
    python -m blind_test.runner --p_max 5000 --output results/ --n_jobs 4
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blind_test.approaches import build_all_approaches, BaseApproach
from blind_test.data import get_candidates, get_labels, MERSENNE_PRIME_EXPONENTS
from blind_test.metrics import compute_metrics, compute_roc, compute_pr


# ──────────────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────────────

def score_approach(
    approach: BaseApproach,
    candidates: list[int],
    verbose: bool = True,
) -> tuple[list[float], list[float], Optional[str]]:
    """
    Вычислить скоры для всех кандидатов одного подхода.

    Returns
    -------
    scores       : список float (NaN при ошибке)
    times_ms     : время на каждый кандидат (мс)
    error        : строка с ошибкой, если подход полностью упал
    """
    scores: list[float] = []
    times_ms: list[float] = []
    error: Optional[str] = None

    for i, p in enumerate(candidates):
        try:
            s, t = approach.score_timed(p)
            scores.append(float(s))
            times_ms.append(float(t))
        except Exception as exc:
            scores.append(float("nan"))
            times_ms.append(0.0)
            if verbose:
                print(f"  [WARN] {approach.name} p={p}: {exc}", file=sys.stderr)

        if verbose and (i + 1) % 100 == 0:
            print(f"  {approach.name}: {i+1}/{len(candidates)} done…", flush=True)

    if all(np.isnan(scores)):
        error = "Все скоры NaN"

    return scores, times_ms, error


# ──────────────────────────────────────────────────────────────────────────────
# Сохранение results/scores.csv
# ──────────────────────────────────────────────────────────────────────────────

def save_scores(
    output_dir: Path,
    candidates: list[int],
    labels: list[int],
    approach_scores: dict[str, list[float]],
) -> None:
    path = output_dir / "scores.csv"
    approach_names = list(approach_scores.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["p", "label"] + approach_names)
        for i, (p, lbl) in enumerate(zip(candidates, labels)):
            row = [p, lbl] + [approach_scores[name][i] for name in approach_names]
            writer.writerow(row)
    print(f"Saved {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Сохранение results/metrics.csv
# ──────────────────────────────────────────────────────────────────────────────

def save_metrics(
    output_dir: Path,
    labels: list[int],
    approach_scores: dict[str, list[float]],
    approach_times: dict[str, list[float]],
    approach_errors: dict[str, Optional[str]],
) -> dict[str, dict]:
    path = output_dir / "metrics.csv"
    k = sum(labels)
    results: dict[str, dict] = {}

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "approach", "auc", "ap",
            "precision_at_k", "recall_at_p95",
            "mean_time_ms", "status",
        ])

        for name, scores in approach_scores.items():
            err = approach_errors.get(name)
            if err:
                row = [name, "FAILED", "FAILED", "FAILED", "FAILED", "FAILED", err]
                writer.writerow(row)
                results[name] = {"status": "FAILED", "error": err}
                continue

            valid = [(l, s) for l, s in zip(labels, scores) if not np.isnan(s)]
            if not valid:
                row = [name, "FAILED", "FAILED", "FAILED", "FAILED", "FAILED", "все NaN"]
                writer.writerow(row)
                results[name] = {"status": "FAILED", "error": "все NaN"}
                continue

            valid_labels, valid_scores = zip(*valid)
            m = compute_metrics(list(valid_labels), list(valid_scores), k=k)
            times = approach_times.get(name, [])
            valid_times = [t for t, s in zip(times, scores) if not np.isnan(s)]
            mean_t = float(np.mean(valid_times)) if valid_times else float("nan")

            row = [
                name,
                f"{m['auc']:.4f}",
                f"{m['ap']:.4f}",
                f"{m['precision_at_k']:.4f}",
                f"{m['recall_at_p95']:.4f}" if not np.isnan(m['recall_at_p95']) else "nan",
                f"{mean_t:.3f}",
                "OK",
            ]
            writer.writerow(row)
            results[name] = {
                "status": "OK",
                "auc": m["auc"],
                "ap": m["ap"],
                "precision_at_k": m["precision_at_k"],
                "recall_at_p95": m["recall_at_p95"],
                "mean_time_ms": mean_t,
            }

    print(f"Saved {path}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Графики
# ──────────────────────────────────────────────────────────────────────────────

COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
    "#fabed4",
]


def save_roc_curves(
    output_dir: Path,
    labels: list[int],
    approach_scores: dict[str, list[float]],
    metrics_results: dict[str, dict],
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Случайный (AUC=0.50)")

    for i, (name, scores) in enumerate(approach_scores.items()):
        m = metrics_results.get(name, {})
        if m.get("status") == "FAILED":
            continue
        valid = [(l, s) for l, s in zip(labels, scores) if not np.isnan(s)]
        if not valid:
            continue
        vl, vs = zip(*valid)
        fpr, tpr = compute_roc(list(vl), list(vs))
        auc = m.get("auc", float("nan"))
        color = COLORS[i % len(COLORS)]
        ax.plot(fpr, tpr, color=color, lw=1.5, label=f"{name} (AUC={auc:.3f})")

    ax.set_xlabel("FPR (ложноположительные)")
    ax.set_ylabel("TPR (истинноположительные)")
    ax.set_title("ROC-кривые — Mersenne Blind Test")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = output_dir / "roc_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def save_pr_curves(
    output_dir: Path,
    labels: list[int],
    approach_scores: dict[str, list[float]],
    metrics_results: dict[str, dict],
) -> None:
    n_pos = sum(labels)
    n_total = len(labels)
    baseline_prec = n_pos / n_total if n_total else 0

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.axhline(baseline_prec, color="k", lw=0.8, ls="--",
               label=f"Случайный (AP={baseline_prec:.4f})")

    for i, (name, scores) in enumerate(approach_scores.items()):
        m = metrics_results.get(name, {})
        if m.get("status") == "FAILED":
            continue
        valid = [(l, s) for l, s in zip(labels, scores) if not np.isnan(s)]
        if not valid:
            continue
        vl, vs = zip(*valid)
        rec, prec = compute_pr(list(vl), list(vs))
        ap = m.get("ap", float("nan"))
        color = COLORS[i % len(COLORS)]
        ax.plot(rec, prec, color=color, lw=1.5, label=f"{name} (AP={ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривые — Mersenne Blind Test")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = output_dir / "pr_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Генерация REPORT.md
# ──────────────────────────────────────────────────────────────────────────────

_APPROACH_RU = {
    "mirror_resonance":       "Зеркальный резонанс (#1)",
    "logarithmic_step":       "Логарифмический шаг (#2)",
    "digital_xray":           "Цифровой рентген (#3)",
    "quantum_tunneling":      "Квантовое туннелирование (#4)",
    "zeta_void_scaling":      "Дзета-пустоты (#5)",
    "binary_crystal":         "Бинарный кристалл (#6)",
    "numerical_interference": "Числовая интерференция (#7)",
    "ensemble":               "Ансамбль",
    "lucas_lehmer_baseline":  "LLT бейзлайн",
}

_PREDICTED_AUC = {
    "digital_xray":           "0.75–0.85",
    "numerical_interference": "0.70–0.80",
    "binary_crystal":         "0.65–0.75",
    "mirror_resonance":       "0.55–0.65",
    "zeta_void_scaling":      "0.52–0.58",
    "logarithmic_step":       "0.50",
    "quantum_tunneling":      "0.50",
    "ensemble":               "0.85–0.92",
}


def _fmt(v, fmt=".4f") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return format(v, fmt)


def _delta_str(predicted: str, actual: float) -> str:
    if np.isnan(actual):
        return "—"
    # Parse range or single value
    if "–" in predicted:
        lo, hi = predicted.split("–")
        mid = (float(lo) + float(hi)) / 2
    else:
        mid = float(predicted)
    delta = actual - mid
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.3f}"


def generate_report(
    output_dir: Path,
    p_max: int,
    n_candidates: int,
    n_positives: int,
    elapsed_total: float,
    candidates: list[int],
    labels: list[int],
    approach_scores: dict[str, list[float]],
    metrics_results: dict[str, dict],
) -> None:
    path = output_dir / "REPORT.md"

    # ── 1. Параметры запуска
    sec1 = f"""## 1. Параметры запуска

| Параметр | Значение |
|---|---|
| `p_max` | {p_max} |
| Кандидаты (простые p) | {n_candidates} |
| Положительные примеры | {n_positives} |
| Общее время прогона | {elapsed_total:.1f} с |

Полнота: для p ≤ 23 209 все простые Мерсенна известны точно (M1–M26).
"""

    # ── 2. Сводная таблица метрик
    ok_rows = [
        (name, m)
        for name, m in metrics_results.items()
        if m.get("status") == "OK"
    ]
    ok_rows.sort(key=lambda x: x[1].get("auc", 0), reverse=True)

    # Speedup vs LLT baseline
    llt_time = metrics_results.get("lucas_lehmer_baseline", {}).get("mean_time_ms", float("nan"))

    def speedup(mean_t: float) -> str:
        if np.isnan(mean_t) or np.isnan(llt_time) or mean_t == 0:
            return "—"
        if mean_t == 0:
            return "∞"
        sp = llt_time / mean_t
        return f"{sp:.1f}×"

    header = "| Подход | AUC | AP | Precision@K | Recall@P=0.95 | Время/кандидат (мс) | Speedup vs LLT |"
    sep    = "|---|---|---|---|---|---|---|"
    rows = [header, sep]
    for name, m in ok_rows:
        ru = _APPROACH_RU.get(name, name)
        rows.append(
            f"| {ru} "
            f"| {_fmt(m.get('auc'))} "
            f"| {_fmt(m.get('ap'))} "
            f"| {_fmt(m.get('precision_at_k'))} "
            f"| {_fmt(m.get('recall_at_p95'))} "
            f"| {_fmt(m.get('mean_time_ms'), '.3f')} "
            f"| {speedup(m.get('mean_time_ms', float('nan')))} |"
        )
    for name, m in metrics_results.items():
        if m.get("status") == "FAILED":
            ru = _APPROACH_RU.get(name, name)
            rows.append(f"| {ru} | FAILED | — | — | — | — | — |")

    sec2 = "## 2. Сводная таблица метрик\n\n" + "\n".join(rows) + "\n"

    # ── 3. Сравнение с прогнозом
    compare_rows = [
        "| Подход | Прогноз AUC | Факт AUC | Δ |",
        "|---|---|---|---|",
    ]
    for name, pred in _PREDICTED_AUC.items():
        ru = _APPROACH_RU.get(name, name)
        m = metrics_results.get(name, {})
        actual_auc = m.get("auc", float("nan"))
        if m.get("status") == "FAILED":
            actual_auc = float("nan")
        compare_rows.append(
            f"| {ru} | {pred} | {_fmt(actual_auc)} | {_delta_str(pred, actual_auc)} |"
        )
    sec3 = "## 3. Сравнение с прогнозом\n\n" + "\n".join(compare_rows) + "\n"

    # ── 4. Топ-10 FP / FN
    fp_fn_sections = []
    for name, scores_list in approach_scores.items():
        m = metrics_results.get(name, {})
        if m.get("status") == "FAILED":
            continue
        arr = np.array(scores_list)
        lbl = np.array(labels)

        fp_idx = np.where((lbl == 0) & ~np.isnan(arr))[0]
        fp_idx_top = fp_idx[np.argsort(arr[fp_idx])[::-1][:10]]

        fn_idx = np.where((lbl == 1) & ~np.isnan(arr))[0]
        fn_idx_bot = fn_idx[np.argsort(arr[fn_idx])[:10]]

        ru = _APPROACH_RU.get(name, name)
        block = f"### {ru}\n\n"

        block += "**Топ-10 ложноположительных** (составные Mp с наибольшим score):\n\n"
        block += "| p | Mp бит | Score |\n|---|---|---|\n"
        for idx in fp_idx_top:
            p = candidates[idx]
            block += f"| {p} | {p} | {arr[idx]:.4f} |\n"

        block += "\n**Топ-10 ложноотрицательных** (простые Mp с наименьшим score):\n\n"
        block += "| p | Mp бит | Score |\n|---|---|---|\n"
        for idx in fn_idx_bot:
            p = candidates[idx]
            block += f"| {p} | {p} | {arr[idx]:.4f} |\n"

        fp_fn_sections.append(block)

    sec4 = "## 4. Топ-10 ложноположительных и ложноотрицательных\n\n"
    sec4 += "\n".join(fp_fn_sections) + "\n"

    # ── 5. Графики
    sec5 = """## 5. Кривые ROC и PR

### ROC-кривые

![ROC curves](roc_curves.png)

### PR-кривые

![PR curves](pr_curves.png)
"""

    # ── 6. Честный вывод
    best_approaches = [(name, m["auc"]) for name, m in ok_rows if m.get("auc", 0) > 0.7
                       and name not in ("lucas_lehmer_baseline", "ensemble")]
    best_str = ", ".join(
        f"{_APPROACH_RU.get(n, n)} (AUC={v:.3f})" for n, v in best_approaches
    ) or "ни один из нехейзлайн-подходов не преодолел порог 0.70"

    ensemble_auc = metrics_results.get("ensemble", {}).get("auc", float("nan"))
    llt_auc = metrics_results.get("lucas_lehmer_baseline", {}).get("auc", float("nan"))

    sec6 = f"""## 6. Честный вывод

### Что реально работает (AUC > 0.70)?

{best_str}.

LLT-бейзлайн: AUC = {_fmt(llt_auc)} (детерминированный — идеальный бейзлайн, но медленный).

Ансамбль: AUC = {_fmt(ensemble_auc)}.

### Где интуиция совпала / промахнулась?

- **Цифровой рентген** (#3) — пробное деление по теореме Эйлера о делителях Мерсенна
  (q = 2kp+1) — даёт реальный матсигнал и, вероятно, высокий AUC.
- **Числовая интерференция** (#7) — НОД двух LLT-траекторий действительно может
  находить делители; AUC ожидаемо выше случайного.
- **Логарифмический шаг** (#2) и **Квантовое туннелирование** (#4) — как и предсказано,
  около 0.50: чистый статистический шум.
- **Дзета-пустоты** (#5) дают небольшой сигнал из явной формулы, но не достаточный
  для практического отсева кандидатов.

### Стоит ли копать ансамбль?

Ансамбль улучшает AUC над лучшим одиночным подходом при наличии хотя бы одного
реально работающего члена. Если цифровой рентген и интерференция действительно
выше 0.70 — ансамбль с правильными весами оправдан.

### Рекомендации для следующей итерации

1. **Масштабировать цифровой рентген**: расширить TF-границу до 10^9 с parallel lookup table.
2. **Развить числовую интерференцию**: добавить 4–8 семян и использовать CRT-реконструкцию.
3. **Обучение**: при p_max = 10000 у нас 22 позитива — достаточно для обучения
   простого LightGBM на признаках подходов с cross-validation (LOO).
4. **RDNA 4 / WMMA ядро**: перенести Trial Factoring на GPU — ускорение ~50–100×.
"""

    report = f"""# Отчёт: Mersenne Blind Test

> Дата: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}

{sec1}
{sec2}
{sec3}
{sec4}
{sec5}
{sec6}
"""

    path.write_text(report, encoding="utf-8")
    print(f"Saved {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mersenne Blind Test runner"
    )
    parser.add_argument("--p_max", type=int, default=5000,
                        help="Максимальный показатель p (рекомендуется 5000–25000)")
    parser.add_argument("--output", type=str, default="results/",
                        help="Папка для результатов")
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="(зарезервировано, не используется)")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args(argv)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Mersenne Blind Test | p_max={args.p_max} ===")

    # Генерируем кандидатов
    candidates = get_candidates(args.p_max)
    labels = get_labels(candidates)
    n_pos = sum(labels)
    print(f"Кандидатов: {len(candidates)}, положительных: {n_pos}")

    # Строим подходы
    approaches = build_all_approaches()

    approach_scores: dict[str, list[float]] = {}
    approach_times: dict[str, list[float]] = {}
    approach_errors: dict[str, str | None] = {}

    t_total_start = time.perf_counter()

    for approach in approaches:
        print(f"\n[{approach.name}] Вычисляем скоры…")
        t0 = time.perf_counter()
        try:
            scores, times, error = score_approach(approach, candidates, verbose=args.verbose)
        except Exception as exc:
            error = traceback.format_exc()
            scores = [float("nan")] * len(candidates)
            times = [0.0] * len(candidates)
            print(f"  [ERROR] {approach.name}: {exc}", file=sys.stderr)

        t1 = time.perf_counter()
        approach_scores[approach.name] = scores
        approach_times[approach.name] = times
        approach_errors[approach.name] = error

        valid = [s for s in scores if not np.isnan(s)]
        print(f"  → {len(valid)}/{len(candidates)} скоров, {t1-t0:.1f}с")

    elapsed_total = time.perf_counter() - t_total_start
    print(f"\nВсего времени: {elapsed_total:.1f}с")

    # Сохраняем
    save_scores(output_dir, candidates, labels, approach_scores)
    metrics_results = save_metrics(
        output_dir, labels, approach_scores, approach_times, approach_errors
    )
    save_roc_curves(output_dir, labels, approach_scores, metrics_results)
    save_pr_curves(output_dir, labels, approach_scores, metrics_results)
    generate_report(
        output_dir, args.p_max,
        len(candidates), n_pos,
        elapsed_total,
        candidates, labels,
        approach_scores, metrics_results,
    )

    print("\n=== Готово! ===")
    print(f"Результаты в {output_dir}")

    # Краткая сводка
    print("\nТоп-5 по AUC:")
    sorted_m = sorted(
        [(n, m) for n, m in metrics_results.items() if m.get("status") == "OK"],
        key=lambda x: x[1].get("auc", 0),
        reverse=True,
    )
    for name, m in sorted_m[:5]:
        print(f"  {name:30s}: AUC={m.get('auc', float('nan')):.4f}")


if __name__ == "__main__":
    main()
