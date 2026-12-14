"""Verify a continuous autocorrelation lower bound using integer arithmetic.

Normal use: python verify.py
Create the saved witness/report: python verify.py --prepare-source PATH --write-report
Requires NumPy and a C++17 compiler (g++ by default). No network access is used.
"""
import argparse
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PRIMES = (2013265921, 1811939329)
ROOTS = (31, 13)
BITS = 25
WEIGHTS = ROOT / "record_weights.u32.gz"
REPORT = ROOT / "certificate.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_moduli():
    for prime, root in zip(PRIMES, ROOTS):
        assert all(prime % d for d in range(2, math.isqrt(prime) + 1)), "Nonprime modulus"
        remaining, divisor, factors = prime - 1, 2, set()
        while divisor * divisor <= remaining:
            if remaining % divisor == 0:
                factors.add(divisor)
                while remaining % divisor == 0:
                    remaining //= divisor
            divisor += 1
        if remaining > 1:
            factors.add(remaining)
        assert pow(root, prime - 1, prime) == 1
        assert all(pow(root, (prime - 1) // q, prime) != 1 for q in factors), "Nonprimitive root"


def exact_coefficients(executable, weights, directory):
    maximum, total = int(weights.max()), int(weights.sum(dtype=np.uint64))
    bound = maximum * total
    product = math.prod(PRIMES)
    if not total or bound >= product:
        raise ValueError("The nonzero coefficient bound must be below the CRT modulus product")
    raw = directory / "input.u32"
    raw.write_bytes(weights.astype("<u4", copy=False).tobytes())
    residues = []
    for index, prime in enumerate(PRIMES):
        output = directory / (str(index) + ".u32")
        subprocess.run([str(executable), str(index), str(raw), str(output)], check=True)
        values = np.fromfile(output, dtype="<u4")
        assert len(values) == 2 * len(weights) - 1
        assert np.all(values < prime)
        residues.append(values)
    p, q = PRIMES
    inverse = pow(p, -1, q)
    # Coefficients and all following aggregates are Python arbitrary-size integers.
    for x, y in zip(residues[0], residues[1]):
        x, y = int(x), int(y)
        value = x + p * (((y - x) * inverse) % q)
        assert value <= bound
        yield value


def aggregates(coefficients):
    total = squares = adjacent = maximum = previous = count = 0
    first = last = None
    for value in coefficients:
        if first is None:
            first = value
        total += value
        squares += value * value
        adjacent += previous * value
        maximum = max(maximum, value)
        previous = last = value
        count += 1
    return dict(sum=total, squares=squares, adjacent=adjacent, maximum=maximum,
                first=first, last=last, count=count)


def self_test(executable, directory):
    cases = ([1], [1, 1], [1, 2], [0, 0, 7, 0],
             [2**25, 17, 2**24, 2**25 - 1, 0, 91, 2**23])
    for case in cases:
        expected = [sum(case[i] * case[k-i] for i in range(len(case))
                        if 0 <= k-i < len(case)) for k in range(2*len(case)-1)]
        actual = list(exact_coefficients(executable, np.array(case, dtype=np.uint32), directory))
        assert actual == expected, "NTT/CRT differs from direct integer convolution"
    for case in ([1], [1, 1], [0, 0, 7, 0]):
        values = [sum(case[i]*case[k-i] for i in range(len(case))
                      if 0 <= k-i < len(case)) for k in range(2*len(case)-1)]
        a = aggregates(values)
        assert 2*a['squares'] + a['adjacent'] == 2 * sum(case)**2 * a['maximum']
    print("Self-tests passed: direct convolution, CRT wraps, zero ends and C = 2/3.", flush=True)


def find_compiler():
    # Some Linux distributions only install versioned compiler executables.
    for name in ["g++"] + [f"g++-{v}" for v in range(16, 8, -1)]:
        path = shutil.which(name)
        if path:
            return path
    return None


def main():
    if not __debug__:
        raise RuntimeError("The exact verifier requires Python assertions. Disable -O and PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-source", type=Path)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--compiler", default=find_compiler())
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O: this verifier requires its assertions")
    if not args.compiler:
        parser.error("Pass --compiler with the path to a GNU C++17 compiler")
    if args.prepare_source and not args.write_report:
        parser.error("Preparing a new witness also requires --write-report")
    prior = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else None
    if args.prepare_source:
        source_bytes = args.prepare_source.read_bytes()
        data = json.loads(source_bytes)
        values = np.array(data['f'], dtype=np.float64)
        assert values.ndim == 1 and len(values) and np.all(np.isfinite(values))
        assert np.all(values >= 0) and values.max() > 0
        weights = np.rint(values / values.max() * (1 << BITS)).astype("<u4")
        packed = gzip.compress(weights.tobytes(), mtime=0)
        WEIGHTS.write_bytes(packed)
        provenance = dict(source_name=args.prepare_source.name, source_sha256=sha(source_bytes),
                          source_reported_fitness=data.get('fitness'),
                          source_intervals=len(values), quantization_bits=BITS,
                          quantization="nearest integer to 2^bits * f / max(f)")
    else:
        if prior is None:
            parser.error("No certificate exists; prepare a source first")
        packed = WEIGHTS.read_bytes()
        weights = np.frombuffer(gzip.decompress(packed), dtype="<u4")
        provenance = prior['provenance']
    verify_moduli()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="aaai-autoconvolution-") as tmp:
        directory = Path(tmp)
        executable = directory / "exact_convolution.exe"
        subprocess.run([args.compiler, "-O3", "-std=c++17", "-static-libgcc", "-static-libstdc++",
                        str(ROOT / "exact_convolution.cpp"), "-o", str(executable)], check=True)
        self_test(executable, directory)
        print("Computing exact convolution for", len(weights), "intervals...", flush=True)
        a = aggregates(exact_coefficients(executable, weights, directory))
    total = int(weights.sum(dtype=np.uint64))
    assert a['sum'] == total**2
    assert a['first'] == int(weights[0])**2 and a['last'] == int(weights[-1])**2
    assert a['count'] == 2*len(weights)-1
    numerator = 2*a['squares'] + a['adjacent']
    denominator = 3*total**2*a['maximum']
    # This integer inequality is the actual certificate for C(f) > 0.96258.
    assert numerator * 100000 > denominator * 96258
    digits = 14
    lower = numerator * 10**digits // denominator
    assert lower * denominator <= numerator * 10**digits < (lower+1)*denominator
    with localcontext() as context:
        context.prec = 50
        approximation = str(Decimal(numerator) / Decimal(denominator))
    result = dict(schema_version=1, provenance=provenance, intervals=len(weights),
                  weights_sha256=sha(weights.tobytes()), gzip_sha256=sha(packed),
                  cpp_lf_sha256=sha((ROOT/'exact_convolution.cpp').read_text(encoding='utf-8').encode('utf-8')),
                  primes=list(PRIMES), primitive_roots=list(ROOTS),
                  coefficient_upper_bound=str(int(weights.max())*total),
                  crt_modulus_product=str(math.prod(PRIMES)), sum_weights=str(total),
                  convolution={k:str(v) for k,v in a.items()},
                  exact_numerator=str(numerator), exact_denominator=str(denominator),
                  decimal_display=approximation,
                  decimal_enclosure=dict(lower_numerator=str(lower), upper_numerator=str(lower+1),
                                         denominator=str(10**digits)),
                  certified_statement="C(f) > 0.96258 for the saved nonnegative step function")
    if args.write_report:
        REPORT.write_text(json.dumps(result, indent=2)+'\n', encoding="utf-8")
    else:
        assert result == prior, "Recomputed certificate differs from the saved report"
    print(result['certified_statement'], flush=True)
    print("Exact-ratio decimal enclosure:", str(lower / 10**digits), str((lower+1)/10**digits), flush=True)
    print("Verified in %.1f seconds" % (time.monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
