"""Divisor sums sigma(X) for up to 128 integers, 2 <= X <= 2**62 - 1.

Input (/input/<id>.in, or stdin when no input file is mounted):
    first integer N, then N integers.
Output (/output/<id>.out, or stdout):
    one line per integer: sigma(X), the sum of its positive divisors.

sigma is multiplicative, so each X is factored into prime exponents
and sigma(X) = prod over p**e || X of (p**(e+1) - 1) / (p - 1).
Factoring strips prime factors up to 1000, settles primes with
deterministic Miller-Rabin for 64-bit inputs (built-in modular pow),
takes perfect squares apart with isqrt, and splits other composites
with Brent's Pollard rho using batched gcd. Results are memoised
across the batch. Standard library only, fully deterministic.
"""

import os
import sys
from math import gcd, isqrt


def _primes_below(limit):
    """All primes <= limit (bytearray sieve of Eratosthenes)."""
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p :: p] = b"\x00" * ((limit - p * p) // p + 1)
    return [p for p in range(2, limit + 1) if sieve[p]]


_TRIAL_PRIMES = _primes_below(1000)

# One gcd against the primorial (product of all trial primes) decides
# whether trial division can find anything: a large prime or a product
# of two large primes has gcd 1 and skips all 168 divisions.
_PRIMORIAL = 1
for _p in _TRIAL_PRIMES:
    _PRIMORIAL *= _p

# Exact for every n < 2**64 when all seven bases are tested.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _split(n):
    """A non-trivial factor of composite n (Brent's Pollard rho)."""
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y = 2
        reach = 1
        product = 1
        g = 1
        fixed = y
        mark = y
        while g == 1:
            fixed = y
            for _ in range(reach):
                y = (y * y + c) % n
            stepped = 0
            while stepped < reach and g == 1:
                mark = y
                batch = min(128, reach - stepped)
                for _ in range(batch):
                    y = (y * y + c) % n
                    product = (product * (fixed - y)) % n
                g = gcd(product, n)
                stepped += batch
            reach <<= 1
        if g == n:
            g = 1
            while g == 1:
                mark = (mark * mark + c) % n
                g = gcd(fixed - mark, n)
        if g != n:
            return g
        c += 1


def _exponents(n):
    """Dict {prime: exponent} for n >= 2."""
    counts = {}
    pending = [n]
    while pending:
        m = pending.pop()
        if m == 1:
            continue
        if gcd(m, _PRIMORIAL) > 1:
            for p in _TRIAL_PRIMES:
                if p * p > m:
                    break
                while m % p == 0:
                    counts[p] = counts.get(p, 0) + 1
                    m //= p
        if m == 1:
            continue
        if _is_prime(m):
            counts[m] = counts.get(m, 0) + 1
            continue
        root = isqrt(m)
        if root * root == m:
            pending.append(root)
            pending.append(root)
            continue
        d = _split(m)
        pending.append(d)
        pending.append(m // d)
    return counts


_sigma_memo = {}


def _sigma(n):
    cached = _sigma_memo.get(n)
    if cached is not None:
        return cached
    total = 1
    for p, e in _exponents(n).items():
        # Geometric series 1 + p + ... + p**e, built iteratively so
        # no pow() or division is needed for the sigma factor.
        term = 1
        power = 1
        for _ in range(e):
            power *= p
            term += power
        total *= term
    _sigma_memo[n] = total
    return total


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    count = numbers[0]
    values = numbers[1 : 1 + count]
    if len(values) < count:  # tolerate a missing or short count
        values = numbers[1:] if len(numbers) > 1 else numbers
    lines = [str(_sigma(x)) if x > 1 else "1" for x in values]
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    try:
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open("/input/" + name, "rb") as handle:
                result = solve(handle.read())
            with open("/output/" + name[:-3] + ".out", "w") as handle:
                handle.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
