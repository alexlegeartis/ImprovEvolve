"""Offline release checks. Run with --full to include exact autoconvolution."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CERTS = ROOT / "certificates"
ORIGINAL = ROOT / "provenance" / "2026-07-25"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrity():
    bundle = ROOT / "deliverable_expA_v2"
    archive = ROOT / "provenance/2026-07-16"
    # The report now sits beside results/ so its original image links resolve.
    moved = {"README.md": (archive, "README.original.txt"),
             "results/05_results.md": (bundle, "05_results.md")}
    for parent in (ROOT, bundle, archive):
        records = (parent / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        for line in records:
            checksum, name = line.split(None, 1)
            base, relative = parent, name
            if parent == archive:
                base, relative = moved.get(name, (bundle, name))
            path = (base / relative).resolve()
            require(path.is_relative_to(base) and digest(path) == checksum,
                    f"Checksum mismatch in {parent.name}: {name}")
        print(f"Verified {len(records)} file hashes in {parent.name}")
    for parent, path in [(ORIGINAL, "resubmit"), (ROOT, "study")]:
        lock = json.loads((parent / path / "protocol/protocol_lock.json").read_bytes())
        require(lock["smoke"] and len(lock["files"]) == 9, "Unexpected protocol metadata")
        for name, checksum in lock["files"].items():
            require(digest(parent / name) == checksum, f"Protocol mismatch: {name}")
        print(f"Verified all nine {path}/ protocol inputs")
    original = (ORIGINAL / "resubmit/protocol/experiment_manifest.yaml").read_bytes()
    mapped = original.replace(b"resubmit/", b"study/").replace(b"resubmit.", b"study.")
    require(mapped == (ROOT / "study/protocol/experiment_manifest.yaml").read_bytes(),
            "Difference in manifest beyond package naming")


def compare(actual, expected, key="results"):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"Different keys: {key}")
        for name, value in expected.items():
            compare(actual[name], value, f"{key}/{name}")
    elif isinstance(expected, list):
        require(len(expected) == len(actual), f"Different lengths: {key}")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{key}/{i}")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12),
                f"{key}: {actual} differs from {expected}")
    else:
        require(actual == expected, f"Mismatch at {key}")


def tables():
    from check_results import compute
    results = compute(lambda name: (ROOT / name).read_bytes())
    # The JSON representation uses strings for budget keys.
    compare(json.loads(json.dumps(results, allow_nan=False)),
            json.loads((ROOT / "reference/results.json").read_bytes()))
    p = results["table_5"]["spherical"]["holm_p"]["improve vs mixed"]
    print(f"Table 5 and Figure 3 numerical checks passed. Spherical Holm p = {p:.8f}")


def packings():
    from study.benchmarks.hex import verify
    for n in (15, 16, 17, 25, 26, 27, 28):
        config = json.loads((ROOT / f"hexagon_data/best_config_{n}.json").read_bytes())
        report = verify((config["centers"], config["angles"]), items=n)
        require(report.feasible and abs(report.outer_side - config["enclosing_side"]) < 1e-10,
                f"Packing failed for n={n}: {report}")
        print(f"HEX {n}: verified L = {report.outer_side:.12f}")


def spherical():
    for args in [
        ("verify_certificate.py", "certificate_9_36_rational.json", "9", "36", "1/5", "199859/1000000"),
        ("verify_certificate.py", "certificate_14_154_rational.json", "14", "154", "sqrt:30/400",
         "root:17,-1,-1", "273725/1000000"),
        ("verify_24_555.py",),
    ]:
        subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=CERTS, check=True)


def autocorrelation(full, compiler):
    import numpy as np
    folder = CERTS / "autocorrelation"
    certificate = json.loads((folder / "certificate.json").read_bytes())
    raw = ROOT / "study/expD_aci/artifacts/adapted_record.json"
    provenance = certificate["provenance"]
    require(digest(raw) == provenance["source_sha256"], "Source record mismatch")
    heights = np.array(json.loads(raw.read_bytes())["f"], dtype=np.float64)
    require(heights.shape == (1600000,) and np.all(np.isfinite(heights)) and
            heights.min() >= 0 and heights.max() > 0, "Invalid source function")
    weights = np.rint(heights / heights.max() * (1 << provenance["quantization_bits"])).astype("<u4")
    require(weights.tobytes() == gzip.decompress((folder / "record_weights.u32.gz").read_bytes()),
            "Quantized weights disagree with the original function")
    print("All 1,600,000 integer weights match the saved construction.", flush=True)
    if full:
        command = [sys.executable, "-B", "-X", "utf8", "verify.py"]
        if compiler:
            command.extend(["--compiler", compiler])
        subprocess.run(command, cwd=folder, check=True)
    else:
        print("Exact convolution skipped. Add --full to verify C(f) > 0.96258 with g++.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the C++17 certificate verifier too")
    parser.add_argument("--integrity-only", action="store_true", help="Only check file digests")
    parser.add_argument("--compiler", help="GNU C++ executable name or absolute path for --full")
    args = parser.parse_args()
    if args.compiler and not args.full:
        parser.error("--compiler requires --full")
    if not __debug__ and not args.integrity_only:
        parser.error("Disable -O and PYTHONOPTIMIZE to run the mathematical checks")
    if args.full and args.integrity_only:
        parser.error("Choose either --full or --integrity-only")
    integrity()
    if not args.integrity_only:
        tables()
        packings()
        sys.stdout.flush()
        spherical()
        autocorrelation(args.full, args.compiler)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
