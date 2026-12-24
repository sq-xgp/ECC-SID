import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from ecc_sid.rec_data import add_digit


class DigitTests(unittest.TestCase):
    def test_last_digit(self):
        rows, counts = add_digit([[1, 2], [3, 4], [1, 2]], ["Z", "M", "A"], 2)
        self.assertEqual(rows, [(1, 2, 1), (3, 4, 0), (1, 2, 0)])
        self.assertEqual(counts[(1, 2)], 2)
        with self.assertRaises(ValueError):
            add_digit([[0]] * 23, list(range(23)), 22)


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"),
                     "requires recommendation stack")
class ModelTests(unittest.TestCase):
    def test_batches(self):
        from ecc_sid.rec_train import batches
        import numpy as np
        lengths = np.arange(109050) % 20 + 1
        a = batches(lengths, 64, 38)
        b = batches(lengths, 64, 38)
        self.assertEqual(len(a), 1704)
        self.assertEqual(len(a[-1][0]), 58)
        order = np.concatenate([x for x, _ in a])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(lengths)))
        np.testing.assert_array_equal(order, np.concatenate([x for x, _ in b]))

    def test_ranking(self):
        from ecc_sid.rec_eval import clean, ranking
        import numpy as np
        import torch
        ids = clean(torch.tensor([[12, 11, 9, 7]]), torch.tensor([[0, 11, 7]]))
        self.assertEqual(ids.tolist(), [[12, 9, 0, 0]])
        result = ranking(np.array([0, 1, 5, 6, 10, 11, 20]))
        self.assertAlmostEqual(result["hr5"], 2/7)
        self.assertAlmostEqual(result["hr10"], 4/7)
        self.assertAlmostEqual(result["hr20"], 6/7)
        self.assertAlmostEqual(result["ndcg5"], (1 + 1/np.log2(6))/7)

    def test_beam_matches_independent_paths(self):
        import numpy as np
        import torch
        from transformers import Qwen3Config
        from ecc_sid.rec_model import Generator
        torch.manual_seed(37)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            Qwen3Config(num_hidden_layers=2, hidden_size=32, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=16).save_pretrained(Path(d))
            cfg = dict(edge=dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=16),
                       sizes=[4, 3, 3, 2, 2])
            sid = np.array([[i, j, i % 3, j % 2, k]
                            for i in range(4) for j in range(3) for k in range(2)])
            m = Generator(cfg, "edge", d, sid).eval()
        h = torch.tensor([[0, 0, 3], [0, 6, 1]])
        with torch.no_grad():
            ids = m.beam(h, 3, check=True)
            self.assertTrue(torch.equal(ids, m.beam(h[:, 1:], 3)))
            for row, hist in enumerate(h):
                beams = [(0., [], tuple())]
                for j, head in enumerate(m.heads):
                    new = []
                    for score, path, raw in beams:
                        ids_in = torch.cat([m.tokens[hist].flatten(), torch.tensor(path).long()])
                        z = m.prefill(ids_in[None]).last_hidden_state[0, -1]
                        valid = sorted({int(s[j]) for s in sid if tuple(s[:j]) == raw})
                        logp = head(z)[valid].log_softmax(-1)
                        for k, tok in enumerate(valid):
                            new.append((score + float(logp[k]), path + [int(m.offsets[j])+tok],
                                        raw + (tok,)))
                    beams = sorted(new, key=lambda v: -v[0])[:3]
                self.assertEqual([tuple(sid[k-1]) for k in ids[row].tolist()],
                                 [v[2] for v in beams])
            # Target prefixes are teacher forced, but the first prediction is causal.
            _, a = m(h, torch.tensor([1, 2]))
            _, b = m(h, torch.tensor([24, 17]))
            torch.testing.assert_close(a[0], b[0])
            self.assertEqual(m.tokens[0].tolist(), [14]*5)
