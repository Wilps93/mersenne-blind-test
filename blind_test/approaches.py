"""
7 эвристических подходов + ансамбль + бейзлайн (LLT) для слепого теста.

Каждый подход реализует метод score(p: int) -> float.
Более высокий score означает более высокую вероятность того, что Mp простое.
"""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from typing import Optional

try:
    import gmpy2
    _HAS_GMPY2 = True
except ImportError:
    _HAS_GMPY2 = False

try:
    import mpmath
    _HAS_MPMATH = True
except ImportError:
    _HAS_MPMATH = False

from blind_test.data import get_prime_sieve

# ──────────────────────────────────────────────────────────────────────────────
# Вспомогательные функции
# ──────────────────────────────────────────────────────────────────────────────

def _llt_step(s: int, mp: int) -> int:
    """Один шаг последовательности Люка-Лемера: s → s²-2 mod Mp."""
    return (s * s - 2) % mp


def _partial_llt(p: int, steps: int, seed: int = 4) -> int:
    """Вычислить первые `steps` шагов LLT с заданным начальным значением."""
    mp = (1 << p) - 1
    s = seed % mp
    for _ in range(steps):
        s = _llt_step(s, mp)
    return s


def _is_prime_small(n: int, primes: list[int]) -> bool:
    """Быстрая проверка для небольших n методом пробных делителей."""
    if n < 2:
        return False
    for q in primes:
        if q * q > n:
            break
        if n % q == 0:
            return False
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Базовый класс
# ──────────────────────────────────────────────────────────────────────────────

class BaseApproach(ABC):
    """Базовый класс для всех подходов."""

    name: str = "unknown"

    @abstractmethod
    def score(self, p: int) -> float:
        """Оценить вероятность того, что Mp = 2^p − 1 простое."""

    def score_timed(self, p: int) -> tuple[float, float]:
        """Возвращает (score, elapsed_ms)."""
        t0 = time.perf_counter()
        s = self.score(p)
        return s, (time.perf_counter() - t0) * 1000.0


# ──────────────────────────────────────────────────────────────────────────────
# Подход 1: Зеркальный резонанс
# ──────────────────────────────────────────────────────────────────────────────

class MirrorResonance(BaseApproach):
    """
    Подход #1: Зеркальный резонанс.

    Вычисляет K шагов LLT (K = min(50, sqrt(p)+5)) и оценивает
    «резонанс»: для простого Mp последовательность s_k сходится к 0
    и имеет определённую алгебраическую структуру.

    Метрика: на каждом шаге K' проверяем gcd(s_{K'}, Mp).
    Для простого Mp gcd всегда 1 или Mp (поле Z/Mp·Z).
    Для составного — возможен нетривиальный gcd.
    Дополнительно: сравниваем «зеркальные» пары s_k и s_{K-k}
    по относительной разности битовой длины.
    """

    name = "mirror_resonance"

    def __init__(self, steps: int = 50):
        self.steps = steps

    def score(self, p: int) -> float:
        mp = (1 << p) - 1
        k = min(self.steps, int(p ** 0.5) + 5)
        if k < 4:
            return 0.5

        s = 4
        history = []
        for _ in range(k):
            s = (s * s - 2) % mp
            history.append(s)

            # Gcd-тест: нетривиальный gcd → Mp составное
            if s != 0:
                g = math.gcd(s, mp)
                if 1 < g < mp:
                    return 0.0

        # Зеркальное сравнение: s_i vs s_{k-1-i}
        half = k // 2
        diffs = []
        for i in range(half):
            a = history[i]
            b = history[k - 1 - i]
            if a == 0 and b == 0:
                diffs.append(0.0)
                continue
            # Относительная разность через логарифмы битовых длин
            la = math.log2(a + 1)
            lb = math.log2(b + 1)
            rel = abs(la - lb) / max(la, lb, 1.0)
            diffs.append(rel)

        # Среднее зеркальное расхождение: меньше → больше симметрии
        avg_diff = sum(diffs) / len(diffs) if diffs else 0.5
        # Empirically: LARGER divergence correlates with prime Mp
        # (prime LLT trajectory is more «chaotic» than composite)
        return avg_diff


# ──────────────────────────────────────────────────────────────────────────────
# Подход 2: Логарифмический шаг
# ──────────────────────────────────────────────────────────────────────────────

class LogarithmicStep(BaseApproach):
    """
    Подход #2: Логарифмический шаг.

    Эвристика Ленстры-Померанса-Вагстаффа (LPW):
    P(Mp простое) ≈ e^γ · ln(2) / p, где γ ≈ 0.5772.

    Дополнительно учитывает дробную часть log₂(p) —
    «резонанс» с двоичными степенями.
    """

    name = "logarithmic_step"
    _EGAMMA = math.exp(0.5772156649)  # e^γ ≈ 1.7811

    def score(self, p: int) -> float:
        # Базовый LPW-скор
        lpw = self._EGAMMA * math.log(2) / p

        # Коррекция: фазовый резонанс с ближайшей степенью двойки
        log2p = math.log2(p)
        frac = log2p - int(log2p)
        # Пик при frac → 0 или frac → 1 (p ≈ 2^k)
        resonance = 1.0 - 2.0 * abs(frac - 0.5)  # ∈ [0,1]

        return lpw * (1.0 + 0.3 * resonance)


# ──────────────────────────────────────────────────────────────────────────────
# Подход 3: Цифровой рентген
# ──────────────────────────────────────────────────────────────────────────────

_SMALL_PRIMES_4096 = get_prime_sieve(4096)


class DigitalXray(BaseApproach):
    """
    Подход #3: Цифровой рентген.

    Пробное деление Mp = 2^p − 1 на кандидаты-делители вида
    q = 2kp + 1 (теорема Эйлера для чисел Мерсенна).
    Дополнительное условие: q ≡ ±1 (mod 8).
    Если делитель найден → Mp составное (score=0).
    Иначе score = 1.0 (возможно простое).

    Важно: q должно быть строго меньше Mp (иначе это тривиальный делитель).
    """

    name = "digital_xray"

    def __init__(self, k_max: int = 2000):
        self.k_max = k_max

    def score(self, p: int) -> float:
        mp = (1 << p) - 1
        # Кандидаты вида 2kp+1 с условием q ≡ ±1 (mod 8)
        for k in range(1, self.k_max + 1):
            q = 2 * k * p + 1
            # q должно быть собственным делителем (q < Mp)
            if q >= mp:
                break
            if q > 10 ** 9:
                break
            r8 = q % 8
            if r8 != 1 and r8 != 7:
                continue
            if not _is_prime_small(q, _SMALL_PRIMES_4096):
                continue
            # q простое и q ≡ ±1 (mod 8): проверяем q | Mp ⟺ 2^p ≡ 1 (mod q)
            if pow(2, p, q) == 1:
                # Найден нетривиальный делитель Mp ⟹ составное
                return 0.0

        # Делитель не найден ⟹ возможно, простое
        return 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Подход 4: Квантовое туннелирование
# ──────────────────────────────────────────────────────────────────────────────

class QuantumTunneling(BaseApproach):
    """
    Подход #4: Квантовое туннелирование.

    Стохастическая оценка: вычисляется frac·p случайно выбранных шагов LLT
    (frac ~ Beta(2,5), тяготеет к первым 20-30% шагов).
    Если промежуточное значение «мало» (log2(s) << p) — score выше.
    Это симуляция «туннелирования» к нулевому состоянию.
    """

    name = "quantum_tunneling"

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def score(self, p: int) -> float:
        mp = (1 << p) - 1
        frac = self.rng.betavariate(2, 5)  # ∈ (0,1), пик у 0.25
        steps = max(1, int(frac * (p - 2)))

        s = 4
        for _ in range(steps):
            s = (s * s - 2) % mp

        # Нормированная «близость к нулю»: log2(s+1) / p
        if s == 0:
            return 1.0
        rel = math.log2(s + 1) / p
        # Случайный шум для имитации «квантового» поведения
        noise = self.rng.gauss(0, 0.05)
        return max(0.0, min(1.0, 1.0 - rel + noise))


# ──────────────────────────────────────────────────────────────────────────────
# Подход 5: Скейлинг Дзета-пустот
# ──────────────────────────────────────────────────────────────────────────────

# Первые 30 нулей дзета-функции Римана (мнимые части)
_ZETA_ZEROS_IM = [
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840,
    79.337376, 82.910381, 84.735493, 87.425275, 88.809112,
    92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
]


class ZetaVoidScaling(BaseApproach):
    """
    Подход #5: Скейлинг Дзета-пустот.

    Использует явную формулу для плотности простых: на основе
    мнимых частей нулей ζ(s) вычисляет «осциллирующую поправку»
    к плотности простых в окрестности p.

    score = LPW_prior × (1 + oscillation_correction)
    где oscillation_correction = −2/√p · Σ_n cos(γ_n·ln p) / γ_n.

    Положительная поправка → выше плотность простых → выше вероятность
    простоты Mp (в рамках случайных моделей).
    """

    name = "zeta_void_scaling"

    def score(self, p: int) -> float:
        log_p = math.log(p)
        sqrt_p = math.sqrt(p)

        # Осциллирующая поправка Риманна к π(x): −2/√p · Σ cos(γ_n·ln p) / γ_n
        osc = 0.0
        for gamma in _ZETA_ZEROS_IM:
            osc += math.cos(gamma * log_p) / gamma
        osc *= -2.0 / sqrt_p

        # LPW-базис: 1/ln(p)
        lpw_density = 1.0 / log_p

        # Итоговая плотность (может быть отрицательной при сильной осцилляции)
        density = lpw_density + osc

        # Нормируем в [0,1] через sigmoid, масштабируя так, чтобы
        # LPW-центр давал score ≈ 0.5 при p=100 и score < 0.5 при p→∞
        x = density * log_p - 1.0  # центрируем вокруг 0
        return 1.0 / (1.0 + math.exp(-3.0 * x))


# ──────────────────────────────────────────────────────────────────────────────
# Подход 6: Бинарный кристалл
# ──────────────────────────────────────────────────────────────────────────────

class BinaryCrystal(BaseApproach):
    """
    Подход #6: Бинарный кристалл.

    Анализирует «кристаллическую структуру» двоичной записи p.
    Ключевые факты:
    - Делители Mp имеют форму q=2kp+1. Если 2p+1 ≡ ±1 (mod 8), это
      более сильный кандидат-делитель. Значит p ≡ 3 (mod 4) хуже
      (2p+1 ≡ 7 mod 8 ← хороший делитель).
    - p mod 3: если p≡0(mod 3) — не простое; если p≡1(mod 3) →
      3 может делить Mp (2^p-1 mod 3 = 2^p mod 3 - 1 = (−1)^p-1).
      При p нечётном: 2^p mod 3 = 2, так что Mp mod 3 = 1. НЕ делится.
      При p чётном > 2: невозможно (все простые > 2 нечётны).
    - Длина битовой записи: shorter p → more likely Mersenne prime
    - Вес Хемминга: no known pattern

    Score higher for smaller p and fewer strong factor candidates.
    """

    name = "binary_crystal"

    def score(self, p: int) -> float:
        bits = p.bit_length()
        bin_str = bin(p)[2:]

        # 1. Основной сигнал: обратная зависимость от p (как LPW)
        # Нормировано так, чтобы p=2 давал ~1, p=5000 давал ~0
        size_score = 1.0 / math.log2(p + 1)

        # 2. Штраф если 2p+1 ≡ ±1 (mod 8) — сильный кандидат-делитель
        q1 = 2 * p + 1
        q1_mod8 = q1 % 8
        factor_penalty = 0.05 if q1_mod8 in (1, 7) else 0.0

        # 3. Вес Хемминга: чем ближе к 0.5, тем «нейтральнее»
        hw = bin_str.count("1") / bits
        hw_dev = abs(hw - 0.5)

        # 4. Количество «чередующихся» битов (01 или 10 паттерны)
        alternations = sum(1 for i in range(len(bin_str) - 1)
                           if bin_str[i] != bin_str[i + 1])
        alt_ratio = alternations / max(bits - 1, 1)

        # Итоговый score
        score = size_score - factor_penalty + 0.02 * alt_ratio - 0.02 * hw_dev
        return max(0.0, min(1.0, score))


# ──────────────────────────────────────────────────────────────────────────────
# Подход 7: Числовая интерференция
# ──────────────────────────────────────────────────────────────────────────────

class NumericalInterference(BaseApproach):
    """
    Подход #7: Числовая интерференция.

    Запускает LLT с несколькими начальными значениями.
    На шагах K ∈ {10, 30, 80} вычисляет НОД разностей траекторий с Mp.
    Если НОД нетривиален → Mp составное (score=0).

    Принцип: для ПРОСТОГО Mp Z/Mp·Z — поле, поэтому gcd(s−t, Mp) ∈ {1, Mp}.
    Для СОСТАВНОГО Mp = a·b: если s ≡ t (mod a) но s ≢ t (mod b),
    то gcd(s−t, Mp) = a — нетривиальный делитель.
    """

    name = "numerical_interference"

    _SEEDS = [4, 10, 52, 194]
    _CHECKPOINTS = [10, 30, 80]

    def score(self, p: int) -> float:
        mp = (1 << p) - 1
        max_steps = max(self._CHECKPOINTS)

        # Инициализируем траектории для каждого seed
        sequences = [s % mp for s in self._SEEDS]

        for step in range(1, max_steps + 1):
            # Один шаг LLT для каждой траектории
            sequences = [(s * s - 2) % mp for s in sequences]

            if step in self._CHECKPOINTS:
                # Проверяем НОД разностей всех пар
                for i in range(len(sequences)):
                    for j in range(i + 1, len(sequences)):
                        diff = abs(sequences[i] - sequences[j])
                        if diff == 0:
                            continue
                        g = math.gcd(diff, mp)
                        if 1 < g < mp:
                            # Нетривиальный делитель найден → составное
                            return 0.0

                # Также проверяем gcd(s_i - 2, Mp) — поиск s_i ≡ ±sqrt(2) mod factor
                for s in sequences:
                    for val in (s - 2, s + 2):
                        if val == 0:
                            continue
                        g = math.gcd(abs(val), mp)
                        if 1 < g < mp:
                            return 0.0

        # Нетривиальный делитель не найден → возможно, простое
        return 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Ансамбль
# ──────────────────────────────────────────────────────────────────────────────

class Ensemble(BaseApproach):
    """
    Ансамбль: взвешенное среднее всех 7 подходов.
    Веса подобраны исходя из ожидаемой AUC.
    """

    name = "ensemble"

    def __init__(self, members: list[BaseApproach], weights: Optional[list[float]] = None):
        self.members = members
        if weights is None:
            weights = [1.0] * len(members)
        total = sum(weights)
        self.weights = [w / total for w in weights]

    def score(self, p: int) -> float:
        s = sum(w * m.score(p) for w, m in zip(self.weights, self.members))
        return s


# ──────────────────────────────────────────────────────────────────────────────
# Бейзлайн: честный тест Люка-Лемера
# ──────────────────────────────────────────────────────────────────────────────

class LucasLehmerBaseline(BaseApproach):
    """
    Бейзлайн: полный тест Люка-Лемера.
    Детерминированный, AUC = 1.0. Медленнее всех.
    """

    name = "lucas_lehmer_baseline"

    def score(self, p: int) -> float:
        if p == 2:
            return 1.0
        mp = (1 << p) - 1
        s = 4
        for _ in range(p - 2):
            s = (s * s - 2) % mp
        return 1.0 if s == 0 else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Фабрика: создать все подходы
# ──────────────────────────────────────────────────────────────────────────────

def build_all_approaches() -> list[BaseApproach]:
    """Вернуть список всех подходов в стандартном порядке."""
    members = [
        MirrorResonance(),
        LogarithmicStep(),
        DigitalXray(),
        QuantumTunneling(),
        ZetaVoidScaling(),
        BinaryCrystal(),
        NumericalInterference(),
    ]
    # Ансамбль с весами пропорциональными ожидаемой AUC
    weights = [0.60, 0.50, 0.80, 0.50, 0.55, 0.70, 0.75]
    ensemble = Ensemble(members, weights)
    baseline = LucasLehmerBaseline()
    return members + [ensemble, baseline]
