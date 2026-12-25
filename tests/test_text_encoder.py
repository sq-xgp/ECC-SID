import unittest
from importlib.util import find_spec

from ecc_sid.datasets import ROOT, read_mapping
from ecc_sid.rq_data import text_encoder
from ecc_sid.rq_embed import pool


class TextEncoderTests(unittest.TestCase):
    def test_config_compatibility(self):
        folder = ROOT / "configs/rqvae"
        legacy = read_mapping(folder / "beauty.json")
        current = read_mapping(folder / "beauty_sbert.json")
        old, new = text_encoder(legacy), text_encoder(current)
        self.assertEqual(new["model_id"], "sentence-transformers/all-mpnet-base-v2")
        self.assertNotEqual(old["weights_sha256"], new["weights_sha256"])
        for k in ["dimension", "max_length", "batch_size", "fields", "pooling"]:
            self.assertEqual(old[k], new[k])
        del legacy["bert"], current["text_encoder"]
        self.assertEqual(legacy, current)
        with self.assertRaises(ValueError):
            text_encoder(dict(bert=old, text_encoder=new))

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_masked_pooling(self):
        import torch
        h = torch.tensor([[[1., 0.], [0., 1.], [9., 9.]],
                          [[8., 8.], [1., 0.], [0., 1.]]])
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        pooled = pool(h, mask, "masked_mean_l2_sqrt_dim")
        torch.testing.assert_close(pooled, torch.ones_like(pooled))
        last = pool(h, mask, "last_l2_sqrt_dim")
        torch.testing.assert_close(last[:, 0], torch.zeros(2))
        torch.testing.assert_close(last.norm(dim=1), torch.full((2,), 2.**0.5))
        with self.assertRaises(ValueError):
            pool(h, mask, "unsupported")
