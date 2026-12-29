"""Offline checks requiring only Python's standard library."""
import csv
import unittest
from unittest.mock import patch

from experiments.stress import cert
from scripts import release_audit as audit


class ExactCosts(unittest.TestCase):
    def test_short_strings(self):
        with (audit.ROOT / "reference/exact.csv").open(newline="", encoding="utf8") as data:
            expected = [{key: int(v) for key, v in row.items()} for row in csv.DictReader(data)]
        self.assertEqual(len(expected), 55)
        self.assertEqual(cert.validate(), expected)

    def test_promise_and_padding(self):
        for n in (0, 1):
            self.assertIsNone(cert.query(n, 1, self.fail))
        bits = (0, 0, 1, 0, 1, 1)
        self.assertEqual(cert.query(len(bits), 1, bits.__getitem__), (2, 3))
        for n in (2, 3, 8, 31, 128):
            self.assertEqual(cert.bound(n, n + 3), cert.bound(n, n - 1))

    def test_large_legal_paths(self):
        with (audit.ROOT / "reference/scaling.csv").open(newline="", encoding="utf8") as data:
            rows = list(csv.DictReader(data))
        self.assertEqual(len(rows), 39)
        for row in rows:
            n, w = int(row["n"]), int(row["w"])
            worst = 0
            for k in range(n + 1):
                seen = set()

                def ask(i):
                    self.assertTrue(0 <= i < n)
                    self.assertNotIn(i, seen)
                    seen.add(i)
                    return int(i >= k)

                self.assertIsNone(cert.query(n, w, ask))
                worst = max(worst, len(seen))
            self.assertEqual(worst, cert.bound(n, w))
            self.assertEqual(worst, int(row["observed_legal"]))


class Distribution(unittest.TestCase):
    def test_unsafe_strings(self):
        cases = [
            ("P0", "pass" + "word" + "=" + "fixture"),
            ("P0", "gh" + "p_" + "X" * 35),
            ("P0", "-----BEGIN " + "PRIVATE " + "KEY-----"),
            ("P1", "/" + "home" + "/example"),
            ("P1", ".".join(map(str, (192, 0, 2, 7)))),
            ("P1", "https" + "://example.invalid"),
            ("P2", "under" + " review" + " at"),
            ("P2", "hand" + "off"),
        ]
        for prefix, value in cases:
            self.assertTrue(any(x.startswith(prefix) for x in audit.risks(value)), prefix)

    def test_malformed_input(self):
        for name, content in (("reference/paired.csv.gz", b"bad"),
                              ("README.md", b"\x00"), ("docs/OUTPUTS.md", b"x" * (audit.LIMIT + 1))):
            with self.assertRaises(ValueError):
                audit.read_text(name, content)

    def test_code_and_results_present(self):
        files = audit.contract()
        self.assertEqual(len([x for x in files if x.startswith("reference/")]), 14)
        self.assertEqual(len([x for x in files if x.startswith("experiments/")]), 40)
        self.assertTrue(audit.PACKED.issubset(files))
        for name in files:
            self.assertEqual(audit.sha((audit.ROOT / name).read_bytes()), files[name])

    def test_history_reader(self):
        # A one-commit fixture kept entirely in memory.
        contents = b"Sample title"
        def fake_git(*args):
            return {
                ("rev-parse", "--is-shallow-repository"): b"false",
                ("for-each-ref", "--format=%(refname) %(objecttype) %(objectname)"):
                    b"refs/heads/main commit abcd",
                ("rev-list", "--all", "HEAD"): b"abcd",
                ("cat-file", "commit", "abcd"): b"Initial implementation",
                ("ls-tree", "-r", "-z", "abcd"): b"100644 blob abc1\tREADME.md\0",
                ("cat-file", "-s", "abc1"): str(len(contents)).encode(),
                ("cat-file", "blob", "abc1"): contents,
            }[args]

        with patch.object(audit, "git", side_effect=fake_git), \
             patch.object(audit.Path, "exists", return_value=True), \
             patch("builtins.print"):
            audit.history({"README.md"})
            contents = b"pass" + b"word" + b"=" + b"x"
            with self.assertRaisesRegex(ValueError, "P0"):
                audit.history({"README.md"})
