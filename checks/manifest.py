"""Verify every file of this release against MANIFEST.sha256.

    python checks/manifest.py            verify
    python checks/manifest.py --write    rewrite the manifest after an intended change

The version-control entry `.git` at the top level is not part of the release. It is
skipped before it is opened, whether it is a folder or a file. Compiled Python files
in `__pycache__` are skipped as well. Anything else that is missing, changed,
unlisted or a symbolic link is an error.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "MANIFEST.sha256"


def present():
    found = {}

    def fail(error):
        sys.exit(f"FAIL unreadable {error.filename}")

    for folder, folders, files in os.walk(ROOT, onerror=fail):
        here = Path(folder)
        for name in folders + files:
            if (here / name).is_symlink():
                sys.exit(f"FAIL symbolic link {(here / name).relative_to(ROOT).as_posix()}")
        if here == ROOT:
            folders[:] = [name for name in folders if name != ".git"]
            files = [name for name in files if name not in (".git", FILE.name)]
        if here.name == "__pycache__":
            files = [name for name in files if not name.endswith(".pyc")]
        for name in files:
            path = here / name
            found[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(found.items()))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--write", action="store_true")
    write = a.parse_args().write
    found = present()
    if write:
        FILE.write_text("".join(f"{h}  {n}\n" for n, h in found.items()))
        print("wrote", len(found), "entries")
        return
    listed = {}
    for line in FILE.read_text().splitlines():
        h, n = line.split("  ", 1)
        if n in listed:
            sys.exit(f"FAIL repeated entry {n}")
        listed[n] = h
    bad = sorted(n for n in listed.keys() | found.keys() if listed.get(n) != found.get(n))
    if bad:
        sys.exit("FAIL missing, changed or unlisted: " + ", ".join(bad))
    print("PASS", len(listed), "files")


if __name__ == "__main__":
    main()
