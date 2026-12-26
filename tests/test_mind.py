import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ecc_sid.mind import read_logs, samples


class MindTests(unittest.TestCase):
    def test_snapshots_and_ties(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            history = "A B C D E F"
            for split in ("train", "dev"):
                folder = root / split
                folder.mkdir()
                (folder / "news.tsv").write_text("A\tc\ts\ttitle\tabstract\tURL\n")
                row = "1\tu\t11/14/2019 1:01:01 PM\t" + history + "\t"
                (folder / "behaviors.tsv").write_text(
                    row + ("G-1 X-0 H-1" if split == "train" else "I-1 J-1") + "\n"
                    + "2\tv\t11/14/2019 2:00:10 PM\tA B\tX-1\n")
            seq, news, stats = read_logs(root, 10)
            self.assertEqual(seq, {"u": list("ABCDEFGHIJ")})
            self.assertEqual(news["A"], "title c s abstract")
            self.assertEqual(stats["tied_final_timestamp"], 1)
            self.assertEqual(stats["raw_users"], 2)

    def test_holdout(self):
        rows = list(samples(list(range(1, 11)), 50, 5))
        self.assertEqual([s[2] for s in rows], [2, 3, 4, 5, 10])
        fewer = list(samples(list(range(1, 11)), 50, 1))
        self.assertEqual(fewer[:-1], rows[:-1])
        self.assertEqual(fewer[-1][:3], rows[-1][:3])
        self.assertEqual(fewer[-1][3], [0]*45+[1, 2, 3, 4, 5])
        self.assertEqual(rows[-2][0], "validation")
        self.assertEqual(rows[-2][1], rows[-1][1])
        self.assertEqual(rows[-1][1], [0]*46+[1, 2, 3, 4])
        self.assertEqual(rows[-1][3], [0]*41+list(range(1, 10)))
        self.assertEqual(list(samples(list(range(1, 64)), 50, 5))[-1][3],
                         list(range(13, 63)))

    @unittest.skipUnless(__import__('importlib.util').util.find_spec("numpy"), "needs NumPy")
    def test_frozen_views(self):
        import numpy as np
        from ecc_sid.mind_views import view
        for length in (10, 31, 63):
            seq = list(range(1, length + 1))
            _, h, target, full = list(samples(seq, 50, 5))[-1]
            for r in range(6):
                actual = view(np.array([h]), np.array([full]), np.array([seq[-6]]), r)
                self.assertEqual(actual.tolist(), [[*h[r:], *seq[-6:-6+r]]])
                self.assertNotIn(target, actual)
            with self.assertRaises(AssertionError):
                view(np.array([h]), np.array([full]), np.array([target]), 1)

    @unittest.skipUnless(__import__('importlib.util').util.find_spec("numpy"), "needs NumPy")
    def test_keep_unused_disambiguation_rows(self):
        import numpy as np
        from ecc_sid.mind_views import share_sid
        from ecc_sid.preprocess import save_json, sha256
        with TemporaryDirectory() as folder:
            src = Path(folder)
            dst = src / "other"
            dst.mkdir()
            np.save(src / "sid.npy", np.array([[1,1,1,1,0], [1,1,1,1,1]]))
            np.save(src / "multiplicity.npy", np.array([2,2]))
            digest = sha256(src / "sid.npy")
            cfg = dict(sizes=[64]*4+[22], items=2, sid_sha256=digest)
            save_json(src / "sid.json", dict(sha256=digest))
            save_json(src / "config.json", cfg)
            share_sid(src, dst, cfg)
            self.assertEqual(sha256(dst / "sid.npy"), digest)
            with self.assertRaises(ValueError):
                share_sid(src, dst, dict(cfg, sizes=[64]*4+[2]))
