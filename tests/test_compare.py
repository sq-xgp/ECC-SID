import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from ecc_sid.datasets import ROOT, read_mapping


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires training stack")
class FairComparison(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(37)
        self.cfg = read_mapping(ROOT / "configs/recommend/beauty_compare.json")

    def test_wire(self):
        import torch
        from ecc_sid.compare_wire import pack, unpack, layout
        t = self.cfg["transport"]
        for mode in ["prefix20", "ordered25", "scored18"]:
            count, bits, scorebits = layout(mode, t)
            key = torch.randint(0, 2**bits, (6, count))
            key[0, -1] = 2**bits-1
            scores = torch.linspace(0, -16, count).expand(6, -1)
            pkt = pack(key, scores, mode, t)
            self.assertEqual(pkt.shape, (6, 45))
            self.assertEqual(pkt.dtype, torch.uint8)
            raw, s = unpack(pkt, mode, t)
            self.assertTrue(torch.equal(key, raw))
            if scorebits:
                self.assertLessEqual(float((s-scores.clip(min=-12)).abs().max()), 6/63+1e-6)
            else:
                self.assertTrue((pkt[:, -1] == 0).all() and (pkt[:, -2] < 64).all())
                self.assertTrue((s[:, 1:] < s[:, :-1]).all())

    def test_tied_item_weights(self):
        import torch
        from transformers import Qwen3Config
        from ecc_sid.rec_model import ItemModel
        from ecc_sid.rec_train import optimizer
        from ecc_sid.compare_wire import send, receive, unpack
        with tempfile.TemporaryDirectory() as d:
            Qwen3Config().save_pretrained(Path(d))
            model = ItemModel(self.cfg, "edge", d).eval()
        h = torch.tensor([[0, 1, 2], [0, 3, 4]])
        y = torch.tensor([10, 6])
        nll, logits = model(h, y)
        self.assertEqual(logits[0].size(1), 12101)
        ref = model.last(h) @ model.embedding.weight[1:].T
        torch.testing.assert_close(logits[0], ref)
        torch.testing.assert_close(nll.mean(), torch.nn.functional.cross_entropy(ref, y-1))
        nll.mean().backward()
        self.assertTrue(model.embedding.weight.grad[7].abs().sum() > 0)
        self.assertEqual(float(model.embedding.weight.grad[0].abs().max()), 0)
        opt = optimizer(model, self.cfg)
        self.assertTrue(all(g["lr"] == 1e-3 for g in opt.param_groups))
        for mode in ["scored18", "ordered25"]:
            t = self.cfg["transport"]
            pkt = send(model, h, mode, t)
            packet_ids = unpack(pkt, mode, t)[0] + 1
            result = receive(model, h, pkt, mode, 1., self.cfg)
            for row, given in zip(result.tolist(), packet_ids.tolist()):
                self.assertTrue(set(row) <= set(given) | {0})

    def test_sid_branch(self):
        import torch
        from transformers import Qwen3Config
        from ecc_sid.rec_model import Generator
        from ecc_sid.compare_wire import send, receive, unpack
        from ecc_sid.rec_eval import clean
        with tempfile.TemporaryDirectory() as d:
            Qwen3Config().save_pretrained(Path(d))
            sid = [[a, b, k, k, 0] for a in range(64) for b in range(4) for k in range(3)]
            self.cfg["sizes"] = [64]*4 + [1]
            model = Generator(self.cfg, "edge", d, sid).eval()
            self.assertEqual(model.pad, 257)
            self.assertEqual(model.heads[-1].out_features, 1)
        h = torch.tensor([[0, 0, 2], [0, 4, 7]])
        t = self.cfg["transport"]
        with torch.no_grad():
            packet = send(model, h, "prefix20", t)
            keys = unpack(packet, "prefix20", t)[0]
            for alpha in (0., .5, 1.):
                keep = receive(model, h, packet, "prefix20", alpha, self.cfg)
                codes = model.codes[keep]
                got = codes[:, :, 0]*64 + codes[:, :, 1]
                self.assertTrue(((got[:, :, None] == keys[:, None]).any(-1) | (keep == 0)).all())
                if alpha == 0.:
                    # Same model, same history, same first two beams.
                    self.assertTrue(torch.equal(keep, clean(model.beam(h, 20), h)))

    def test_scored_twenty(self):
        import torch
        from ecc_sid.compare_wire import pack, unpack
        from ecc_sid.compare_report import decode
        import numpy as np
        t = self.cfg["transport"]
        keys = torch.arange(12100, 12080, -1)[None]
        scores = torch.linspace(0, -14, 20)[None]
        with self.assertRaises(ValueError):
            pack(keys, scores, "scored20", t)
        t.update(item_scored=20, budget_bytes=50)
        packet = pack(keys, scores, "scored20", t)
        self.assertEqual(packet.shape, (1, 50))
        np.testing.assert_array_equal(keys.numpy(), decode("scored20", packet.numpy()))
        _, restored = unpack(packet, "scored20", t)
        self.assertLessEqual((restored-scores.clip(min=-12)).abs().max().item(), 6/63+1e-6)

    def test_byte_prefix_and_request_weight(self):
        import numpy as np
        from ecc_sid.compare_run import coverage
        from ecc_sid.compare_wire import fusion_weight
        import torch
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            np.save(p / "sid.npy", np.array([[0, 0], [63, 63], [63, 63]], dtype=np.uint8))
            stats = coverage(p, np.array([[4095]]), np.array([2]), "prefix20")
            self.assertEqual(stats["covered"], 1)
            self.assertEqual(stats["candidates_mean"], 2.)
        w = torch.tensor([.25,.75], requires_grad=True)
        prior = torch.ones(2,20)
        weights = fusion_weight(lambda h,k,p: w, prior, prior, prior)
        self.assertEqual(tuple(weights.shape), (2, 1))
        (weights * prior).sum().backward()
        torch.testing.assert_close(w.grad, torch.tensor([20.,20.]))
        with self.assertRaises(ValueError):
            fusion_weight(lambda h,k,p: w*2, prior, prior, prior)

    def test_semantic_depths(self):
        import numpy as np
        import torch
        from transformers import Qwen3Config
        from ecc_sid.rec_model import Generator
        from ecc_sid.compare_wire import send,receive
        from ecc_sid.compare_report import decode
        from ecc_sid.rec_eval import clean
        from ecc_sid.beauty_depth import losses
        paths = [[a,b,c,d,0] for a in range(64) for b in range(3)
                 for c in range(4) for d in range(2)]
        self.cfg["sizes"]=[64]*4+[1]
        with tempfile.TemporaryDirectory() as temp:
            Qwen3Config().save_pretrained(Path(temp))
            model=Generator(self.cfg,"edge",temp,paths).eval()
        h=torch.tensor([[0,0,2],[0,2,3]])
        with torch.inference_mode():
            expected=clean(model.beam(h,20),h)
            for depth in (1,3):
                t=self.cfg["transport"]
                t.update(prefix_depth=depth,budget_bytes=15*(1+depth))
                packet=send(model,h,"prefix20",t)
                keys=decode("prefix20",packet.numpy(),depth)
                self.assertEqual(keys.shape,(2,20))
                actual=receive(model,h,packet,"prefix20",0.,self.cfg)
                self.assertTrue(torch.equal(expected,actual))
        loss=losses(np.array([1,4,5,12,0]),np.array([10,0,13,2,0]),
                    np.array([1,0,1,1,0],dtype=bool))
        self.assertEqual([loss[k] for k in ("lost10","missing_prefix10","gained10")],[2,1,1])
