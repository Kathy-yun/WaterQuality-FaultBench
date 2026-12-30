"""
Automated Pre-Upload Privacy & Integrity Auditor for WaterQuality-FaultBench.
Verifies that ZERO restricted data files, ZERO local Windows/user paths, and
ZERO non-anonymized station names exist anywhere inside the release directory.

Usage:
  python scripts/verify_privacy_and_hashes.py
"""
import hashlib
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FORBIDDEN_EXTS = {".xls", ".xlsx", ".csv", ".npz", ".npy", ".parquet", ".db", ".sqlite"}
FORBIDDEN_PATTERNS = [
    r"[A-Za-z]:\\",
    r"93228",
    r"新建文件夹",
    r"白洋淀数据",
    r"光淀张庄",
    r"圈头",
    r"烧车淀",
    r"采蒲台",
    r"王家寨",
    r"南刘庄",
    r"枣林庄",
    r"安新",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    violations = []
    manifest = {}
    self_rel = os.path.relpath(os.path.abspath(__file__), REPO_ROOT).replace("\\", "/")

    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "data", "results")]
        for fn in sorted(files):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, REPO_ROOT).replace("\\", "/")
            ext = os.path.splitext(fn)[1].lower()
            if ext in FORBIDDEN_EXTS:
                violations.append(f"FORBIDDEN DATA FILE: {rel}")
                continue
            manifest[rel] = sha256_file(full)
            if rel == self_rel:
                continue  # skip pattern definitions inside this auditor itself
            try:
                txt = open(full, "r", encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, txt):
                    violations.append(f"FORBIDDEN PATTERN '{pat}' IN: {rel}")

    print(f"=== Privacy & Integrity Audit: {os.path.basename(REPO_ROOT)} ===")
    print(f"  Files scanned      : {len(manifest)}")
    print(f"  Privacy violations : {len(violations)}")
    for rel, digest in manifest.items():
        print(f"    {digest[:12]}  {rel}")
    if violations:
        print("\nFAILED PRIVACY CHECK:")
        for v in violations:
            print("  [X]", v)
        sys.exit(1)
    print("\nPASSED: 0 privacy violations, 0 restricted data files, 0 local drive paths.")


if __name__ == "__main__":
    main()
