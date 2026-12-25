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
