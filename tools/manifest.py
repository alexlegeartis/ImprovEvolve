"""Build the release manifest from tracked files in a clean Git checkout."""
import argparse
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"


def build():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    files = sorted(name for name in tracked.decode("utf-8").split("\0")
                   if name and name != MANIFEST.name)
    if "verify.py" not in files or "tools/manifest.py" not in files:
        raise SystemExit("Run in the ImprovEvolve checkout after staging release files.")
    lines = []
    for name in files:
        path = ROOT / name
        if path.is_symlink() or "\n" in name or "\r" in name:
            raise SystemExit(f"Unsupported release path: {name!r}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    return "".join(lines).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the tracked set or contents differ")
    args = parser.parse_args()
    expected = build()
    if args.check:
        if MANIFEST.read_bytes() != expected:
            raise SystemExit("The manifest differs from the checkout. Review changes and run python tools/manifest.py.")
        print("The release manifest matches every tracked file except itself.")
    else:
        MANIFEST.write_bytes(expected)
        print(f"Updated {MANIFEST.name}")


if __name__ == "__main__":
    main()
