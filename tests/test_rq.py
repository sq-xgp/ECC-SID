import unittest
from importlib.util import find_spec

from ecc_sid.rq_data import content
from ecc_sid.rq_metrics import catalog_stats, codebook_sizes, update_bests


class RQTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(codebook_sizes(dict(num_quantizers=4, codebook_size=32)), [32] * 4)
        self.assertEqual(codebook_sizes(dict(codebook_sizes=[16, 64])), [16, 64])
        for invalid in ([], [64, 0], [True], 64):
            with self.assertRaises(ValueError):
                codebook_sizes(dict(codebook_sizes=invalid))
        with self.assertRaises(ValueError):
            codebook_sizes(dict(codebook_sizes=[64], num_quantizers=2))

    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_mixed_prefix_stats(self):
        import numpy as np
        codes = np.array([[0, 3, 1], [1, 0, 1], [1, 0, 1], [1, 0, 2]])
        metrics = catalog_stats(codes, [2, 4, 3])
        self.assertEqual(metrics["unique_prefix"], [2, 2, 3])
        self.assertEqual(metrics["collision_rate"], 0.25)
        with self.assertRaises(ValueError):
            catalog_stats(codes, [2, 2, 3])

    @unittest.skipUnless(find_spec("torch") and find_spec("autoencoders"), "requires RQ stack")
    def test_mixed_codebooks(self):
        import torch
        from ecc_sid.datasets import ROOT, read_mapping
        from ecc_sid.rq_train import build
        cfg = read_mapping(ROOT / "configs/rqvae/beauty.json")
        sizes = [4, 8, 3, 5]
        cfg["rq"]["codebook_sizes"] = sizes
        torch.manual_seed(37)
        torch.set_num_threads(1)
        net = build(cfg, "cpu")
        x = torch.randn(32, 768)
        out = net(x)
        out.loss.backward()
        self.assertEqual([t.num_embeddings for t in net.codebooks], sizes)
        self.assertTrue(all(t.weight.grad is not None for t in net.codebooks))
        codes = out.codebook_indices
        self.assertTrue((codes >= 0).all() and (codes < torch.tensor(sizes)).all())
        copy = build(cfg, "cpu")
        copy.load_state_dict(net.state_dict())
        self.assertTrue(torch.equal(copy.eval()(x).codebook_indices, codes))

    def test_content(self):
        row = dict(title=None, categories=[["A", "B"], ["A", "C"]], description=" x  y ")
        self.assertEqual(content(row, ["title", "categories", "description"]), "A B C x y")

    def test_independent_bests_and_strict_patience(self):
        best, stale = {}, 0

        def step(epoch, loss=4.0, recon=3.0, rate=0.5):
            nonlocal stale
            metrics = dict(val_loss=loss, val_recon=recon, collision_rate=rate)
            changed, stale = update_bests(best, stale, metrics, epoch)
            return changed

        self.assertEqual(step(1), ["loss", "recon", "collision"])
        for i in range(2, 51):
            self.assertEqual(step(i), [])
        self.assertEqual(stale, 49)
        self.assertEqual(step(51, rate=0.4), ["collision"])
        self.assertEqual(stale, 0)
        self.assertEqual(step(52, recon=2.5), ["recon"])
        self.assertEqual(step(53, loss=3.9), ["loss"])
        self.assertEqual({k: v["epoch"] for k, v in best.items()},
                         {"collision": 51, "recon": 52, "loss": 53})
        for i in range(54, 104):
            self.assertEqual(step(i, loss=3.9, recon=2.5, rate=0.4), [])
        self.assertEqual(stale, 50)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            update_bests({}, 0, dict(val_loss=float("nan")), 1)
