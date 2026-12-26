"""Check manifest.py on temporary copies, with and without version-control data.

    python checks/test_manifest.py

The version-control entries below are plain placeholder files. Git is never run.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def skip(folder, names):
    top = Path(folder) == ROOT
    return [n for n in names if n == "__pycache__" or (top and n == ".git")]


class Manifest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "release"
        shutil.copytree(ROOT, self.root, ignore=skip)

    def tearDown(self):
        self.temporary.cleanup()

    def run_check(self, *arguments):
        return subprocess.run([sys.executable, "-B", str(self.root / "checks/manifest.py"), *arguments], capture_output=True, text=True)

    def accepted(self):
        r = self.run_check()
        self.assertEqual(r.returncode, 0, r.stderr)

    def refused(self, name):
        r = self.run_check()
        self.assertEqual(r.returncode, 1)
        self.assertIn(name, r.stderr)

    def add(self, name, text="placeholder\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_plain_copy(self):
        self.accepted()

    def test_clone_folder(self):
        for name in ("HEAD", "config", "hooks/pre-commit.sample", "objects/ab/cdef"):
            self.add(f".git/{name}")
        self.accepted()
        before = (self.root / "MANIFEST.sha256").read_bytes()
        self.assertEqual(self.run_check("--write").returncode, 0)
        self.assertEqual((self.root / "MANIFEST.sha256").read_bytes(), before)

    def test_clone_folder_is_never_opened(self):
        self.add(".git/HEAD")
        (self.root / ".git").chmod(0)
        try:
            self.accepted()
        finally:
            (self.root / ".git").chmod(0o700)

    def test_worktree_file(self):
        self.add(".git", "gitdir: elsewhere\n")
        self.accepted()

    def test_real_differences_are_refused_in_a_clone(self):
        self.add(".git/HEAD")
        for name in ("extra.txt", ".gitignore", "code/.git/config", "results/extra.csv", "code/__pycache__/notes.txt"):
            with self.subTest(name):
                path = self.add(name)
                self.refused(name)
                path.unlink()
        path = self.root / "results/cuts.csv"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        self.refused("results/cuts.csv")
        path.unlink()
        self.refused("results/cuts.csv")
        path.write_bytes(original)
        self.accepted()

    def test_links_are_refused(self):
        for name, target in (("linked.csv", "results/cuts.csv"), ("linked", "results"), (".git", "results")):
            with self.subTest(name):
                os.symlink(self.root / target, self.root / name)
                self.refused(name)
                (self.root / name).unlink()


if __name__ == "__main__":
    unittest.main()
