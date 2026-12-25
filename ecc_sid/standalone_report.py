"""Audit the eight Beauty test groups independently of any collaborative protocol."""
import argparse
from pathlib import Path
import numpy as np

from .compare_report import verify
from .datasets import read_mapping
from .preprocess import save_json, sha256
from .rec_report import compare, validation_trace


def report(run):
    cfg = read_mapping(run / "config.json")
    val = dict(np.load(run / "item/validation.npz"))
    test = dict(np.load(run / "item/test.npz"))
    assert len(np.unique(test["u"])) == len(test["u"]) == 22363
    np.testing.assert_array_equal(test["u"], val["u"])
    np.testing.assert_array_equal(test["h"], val["h"])
    if cfg["realtime"] == 1:
        np.testing.assert_array_equal(test["rt"], np.column_stack((test["h"][:, 1:], val["y"])))
    for name in ("train.npz", "validation.npz", "test.npz"):
        if sha256(run / "sid" / name) != sha256(run / "item" / name):
            raise ValueError(f"different samples in {name}")
    results, scores, pairs = {}, {}, {}
    for alg in ("sid", "item"):
        d = run / alg
        for side in ("cloud", "edge"):
            full = read_mapping(d / f"{side}_results.json")
            trace = validation_trace(d / side, cfg)
            assert full["epoch"] == trace[-1]["best"]["ndcg5"]["epoch"]
            assert full["sha256"] == sha256(d / side / "best_ndcg5.pt")
            for mode, field in (("history", "h"), ("realtime", "rt")):
                k = f"{alg}_{side}_{mode}"
                with np.load(d / f"{side}_{mode}.npz") as preds:
                    metrics = verify(preds, test, test[field], full[mode], scores, k)
                results[k] = dict(epoch=full["epoch"], **metrics)
                if mode == "realtime":
                    pairs[k + "_minus_history"] = compare(scores[k], scores[f"{alg}_{side}_history"])
                if alg == "item":
                    name = f"sid_{side}_{mode}"
                    pairs[name + "_minus_item"] = compare(scores[name], scores[k])
    save_json(run / "standalone.json", dict(results=results, paired=pairs, config=cfg))
    print("Verified eight matched groups", len(test["u"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
