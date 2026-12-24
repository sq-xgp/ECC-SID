import unittest

from ecc_sid.rq_data import content
from ecc_sid.rq_metrics import update_bests


class RQTests(unittest.TestCase):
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
