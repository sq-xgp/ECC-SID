import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(find_spec("numpy"), "needs NumPy")
class FrozenCatalogTest(unittest.TestCase):
    def test_order_independent(self):
        from ecc_sid.sid_table import allocate
        x, f, sizes = allocate([[0]*4, [1]*4, [0]*4], ["a2", "a0", "a1"], [2]*4)
        self.assertEqual(sizes, [2]*4+[2])
        self.assertEqual(x[:, -1].tolist(), [1, 0, 0])
        self.assertEqual(f.tolist(), [2, 1, 2])
        y, _, _ = allocate([[0]*4, [1]*4, [0]*4], ["a1", "a0", "a2"], [2]*4)
        self.assertEqual(y[::-1].tolist(), x.tolist())

    def test_bounds(self):
        from ecc_sid.sid_table import allocate
        for n in (1, 9, 16, 22, 257):
            a, _, sizes = allocate([[0]*4]*n, list(range(n)), [32]*4)
            self.assertEqual(sizes[-1], n)
            self.assertEqual(a[:, -1].tolist(), list(range(n)))
        with self.assertRaises(ValueError):
            allocate([[0]*4]*2, ["X", "X"], [32]*4)
        with self.assertRaises(ValueError):
            allocate([[-1]*4], ["X"], [32]*4)

    def test_versioning(self):
        from ecc_sid.sid_table import freeze
        from ecc_sid.datasets import read_mapping
        with TemporaryDirectory() as d:
            cfg = {}
            info = freeze(Path(d), cfg, ["a", "z"], [[0]*4, [1]*4], [64]*4, "digest")
            self.assertEqual(cfg["sizes"], [64]*4+[1])
            self.assertEqual(cfg["rq_sha256"], "digest")
            self.assertEqual(cfg["sid_sha256"], info["sha256"])
            self.assertEqual(read_mapping(Path(d)/"sid.json")["k5"], 1)
