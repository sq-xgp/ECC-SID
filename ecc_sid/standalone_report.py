"""Audit matched Beauty test groups independently of any collaborative protocol."""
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
    variants = ["sid", "item"]
    modes = [("history", "h"), ("realtime", "rt")]
    if (run / "sbert").exists():
        variants.append("sbert")
        modes.append(("realtime2", "rt2"))
        test["rt2"] = np.load(run / "sid/rt2.npy")
        np.testing.assert_array_equal(test["rt2"][:, :-1], test["rt"][:, 1:])
        assert not (test["rt"] == test["rt2"][:, -1:]).any()
        for variant in variants:
            for file in ("train.npz", "validation.npz", "test.npz", "rt2.npy"):
                assert sha256(run / variant / file) == sha256(run / "sid" / file)
    results, scores, pairs = {}, {}, {}
    for alg in variants:
        d = run / alg
        for side in ("cloud", "edge"):
            full = read_mapping(d / f"{side}_results.json")
            trace = validation_trace(d / side, cfg)
            assert full["epoch"] == trace[-1]["best"]["ndcg5"]["epoch"]
            assert full["sha256"] == sha256(d / side / "best_ndcg5.pt")
            for mode, field in modes:
                k = f"{alg}_{side}_{mode}"
                with np.load(d / f"{side}_{mode}.npz") as preds:
                    metrics = verify(preds, test, test[field], full[mode], scores, k)
                results[k] = dict(epoch=full["epoch"], **metrics)
                if mode != "history":
                    pairs[k + "_minus_history"] = compare(scores[k], scores[f"{alg}_{side}_history"])
                if alg == "item":
                    name = f"sid_{side}_{mode}"
                    pairs[name + "_minus_item"] = compare(scores[name], scores[k])
                if alg == "sbert":
                    for other in ("sid", "item"):
                        pairs[k + "_minus_" + other] = compare(scores[k], scores[f"{other}_{side}_{mode}"])
    assert len(results) == len(variants)*2*len(modes)
    save_json(run / "standalone.json", dict(results=results, paired=pairs, config=cfg))
    print("Verified matched groups", len(results), "users", len(test["u"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
