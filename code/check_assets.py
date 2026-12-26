"""Verify locally acquired public snapshots. No model loading and no network access."""

from pathlib import Path
import json
import argparse
import hashlib

INDEX = Path(__file__).resolve().parents[1] / "protocols/assets.json"


def digest(path, algorithm):
    if algorithm == "git_blob":
        h = hashlib.sha1()
        h.update(b"blob " + str(path.stat().st_size).encode("ascii") + bytes([0]))
    elif algorithm == "sha256":
        h = hashlib.sha256()
    else:
        raise ValueError(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def audit(root, record):
    for name, item in record["files"].items():
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(p)
        if isinstance(item, str):
            mode, expected = "git_blob", item
        else:
            mode, expected = item["algorithm"], item["value"]
            if p.stat().st_size != item["size"]:
                raise ValueError(f"unexpected file size {p}")
        if digest(p, mode) != expected:
            raise ValueError(f"asset does not match the pinned source {p}")


def main():
    groups = json.loads(INDEX.read_text())
    entries = {**groups["repositories"], **groups["models"]}
    p = argparse.ArgumentParser(description=__doc__)
    for k in entries:
        p.add_argument("--" + k, type=Path)
    args = p.parse_args()
    checks = [k for k in entries if getattr(args, k) is not None]
    if not checks:
        p.error("supply at least one local asset directory")
    for k in checks:
        audit(getattr(args, k), entries[k])
        print(k, entries[k]["revision"], len(entries[k]["files"]), "files verified", flush=True)


if __name__ == "__main__":
    main()
