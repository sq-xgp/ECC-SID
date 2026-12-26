import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "training stack")
class DistributedTests(unittest.TestCase):
    def test_all_batch_sizes(self):
        from ecc_sid.rec_ddp import span
        for n in range(1,65):
            parts=[list(range(*span(n,r,8))) for r in range(8)]
            self.assertEqual(sum(parts,[]),list(range(n)))
            self.assertLessEqual(max(map(len,parts)),8)
        self.assertEqual([span(6,r,8) for r in (6,7)],[(6,6),(6,6)])

    def test_gradient(self):
        from ecc_sid.rec_ddp import LocalSum,span
        import torch
        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer=torch.nn.Linear(3,5,dtype=torch.float64)
            def forward(self,x,y):
                return (self.layer(x)-y).square(),None
        net=Stub()
        wrapper=LocalSum(net)
        for n in (1,6,8,9,63,64):
            x=torch.randn(n,3,dtype=torch.float64)
            y=torch.randn(n,5,dtype=torch.float64)
            net.zero_grad()
            net(x,y)[0].mean().backward()
            ref=[p.grad.clone() for p in net.parameters()]
            net.zero_grad()
            for r in range(8):
                lo,hi=span(n,r,8)
                (wrapper(x[lo:hi],y[lo:hi])*(8/(5*n))).backward()
            for p,t in zip(net.parameters(),ref):
                torch.testing.assert_close(p.grad/8,t,rtol=1e-12,atol=1e-12)

    def test_stale_and_done_never_signal(self):
        from ecc_sid.ddp_boundary import freeze_boundary
        from unittest.mock import patch
        with TemporaryDirectory() as name:
            d=Path(name)
            row=d/"epoch_0001.json"
            row.write_text(json.dumps({"stale":0}))
            os.utime(row,(time.time()-3,time.time()-3))
            with patch("os.kill") as kill:
                self.assertFalse(freeze_boundary(row,100,1,d,5))
                row.write_text(json.dumps({"stale":5}))
                self.assertFalse(freeze_boundary(row,100,1,d,5))
                (d/"done.json").touch()
                self.assertFalse(freeze_boundary(row,100,1,d,5))
                kill.assert_not_called()
