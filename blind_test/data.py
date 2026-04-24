"""Данные: известные показатели простых Мерсенна M1–M52 и генерация кандидатов."""

from __future__ import annotations

# Все известные показатели простых Мерсенна Mp = 2^p - 1 (M1 … M52)
MERSENNE_PRIME_EXPONENTS: list[int] = [
    2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127,
    521, 607, 1279, 2203, 2281, 3217, 4253, 4423,
    9689, 9941, 11213, 19937, 21701, 23209,
    44497, 86243, 110503, 132049, 216091, 756839, 859433,
    1257787, 1398269, 2976221, 3021377, 6972593, 13466917,
    20996011, 24036583, 25964951, 30402457, 32582657,
    37156667, 42643801, 43112609, 57885161, 74207281,
    77232917, 82589933, 136279841,
]

# До этого значения все простые Мерсенна известны точно (проверены полностью)
KNOWN_COMPLETE_UP_TO = 23209  # M1…M26 — исчерпывающая проверка


def get_prime_sieve(n: int) -> list[int]:
    """Решето Эратосфена: список простых ≤ n."""
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i, v in enumerate(sieve) if v]


def get_candidates(p_max: int) -> list[int]:
    """Все простые p в [2, p_max] — кандидаты (Mp = 2^p−1 составное при составном p)."""
    return get_prime_sieve(p_max)


def get_labels(candidates: list[int]) -> list[int]:
    """1 если Mp — простое (в списке M1-M52), 0 иначе."""
    mersenne_set = set(MERSENNE_PRIME_EXPONENTS)
    return [1 if p in mersenne_set else 0 for p in candidates]
