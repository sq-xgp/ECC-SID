"""Check each recommendation against users, visible history, and the actual wire bytes."""
from pathlib import Path
import argparse
import json
import numpy as np

from .datasets import read_mapping
from .rec_report import compare, validation_trace, values
from .preprocess import save_json, sha256


def decode(mode, packets, depth=2):
    # Independent NumPy decoder for the fixed Beauty deployment.
    n, k, s = {"scored20": (20, 14, 6), "prefix20": (20, 6*depth, 6), "scored18": (18, 14, 6), "ordered25": (25, 14, 0)}[mode]
    expected = 15*(depth+1) if mode == "prefix20" else (50 if mode == "scored20" else 45)
    assert packets.dtype == np.uint8 and packets.shape[1] == expected
    bits = np.unpackbits(packets, axis=1, bitorder="little")
    m = n*(k+s)
    assert not bits[:, m:].any()
    packed = bits[:, :m].reshape(len(bits), n, k+s) @ (1 << np.arange(k+s))
    if s:
        scores = packed % (1 << s)
        assert not scores[:, 0].any() and (np.diff(scores, axis=1) >= 0).all()
    keys = packed >> s
    assert (np.diff(np.sort(keys, axis=1), axis=1) > 0).all()
    return keys


def verify(out, test, hist, metric, save_scores, label):
    np.testing.assert_array_equal(out["target"], test["y"])
    np.testing.assert_array_equal(out["user"], test["u"])
    ids = out["items"]
    assert ids.min() >= 0 and ids.max() <= 12101
    assert not ((ids[:, :-1] == 0) & (ids[:, 1:] > 0)).any()
    ordered = np.sort(ids, axis=1)
    assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, :-1] > 0)).any()
    assert not ((ids[..., None] == hist[:, None]) & (ids[..., None] > 0)).any()
    rank = ((ids == test["y"][:, None]) * np.arange(1, ids.shape[1]+1)).sum(1)
    np.testing.assert_array_equal(out["rank"], rank)
    save_scores[label] = values(rank)
    for name, scores in save_scores[label].items():
        assert abs(metric[name] - scores.mean()) < 1e-10
    count = (ids > 0).sum(1)
    assert metric["short"] == int((count < ids.shape[1]).sum())
    return dict(list_mean=float(count.mean()), list_min=int(count.min()),
                catalog_returned=int(len(np.unique(ids[ids > 0]))),
                hits10=int(((rank > 0) & (rank <= 10)).sum()), **metric)


def audit(run):
    cfg = read_mapping(run / "config.json")
    ranked, training, resources, protocols, scores = {}, {}, {}, {}, {}
    sid = np.load(run / "sid/sid.npy")
    assert len(np.unique(sid, axis=0)) == 12101
    test = dict(np.load(run / "item/test.npz"))
    assert len(test["y"]) == len(np.unique(test["u"])) == 22363
    for name in ("train.npz", "test.npz", "validation.npz", "validation_stale.npy"):
        assert sha256(run / "item" / name) == sha256(run / "sid" / name)
    picked = {}
    for alg in ("sid", "item"):
        folder = run / alg
        resources[alg] = read_mapping(folder / "resources.json")
        for tag in ("cloud", "edge"):
            summary = read_mapping(folder / (tag+"_results.json"))
            trace = validation_trace(folder / tag, cfg)
            training[alg+"_"+tag] = trace
            assert summary["epoch"] == trace[-1]["best"]["ndcg5"]["epoch"]
            assert summary["sha256"] == sha256(folder / tag / "best_ndcg5.pt")
            for suffix, field in [("history", "h"), ("realtime", "rt")]:
                label = alg+"_"+tag+"_"+suffix
                result = np.load(folder / (tag+"_"+suffix+".npz"))
                ranked[label] = verify(result, test, test[field], summary[suffix], scores, label)
        lock = read_mapping(folder / "locked.json")
        joint = read_mapping(folder / "joint.json")
        assert joint["lock_sha256"] == sha256(folder / "locked.json")
        criterion = lambda x: (x["ndcg5"], x["hr10"], -x["useful_bits"], -x["alpha"])
        winner = max(lock["grid"], key=criterion)
        assert winner["mode"] == lock["winner"] == joint["selected"]
        picked[alg] = lock["winner"]
        protocols[alg] = lock
        for mode, metric in joint["results"].items():
            rows = [v for v in lock["grid"] if v["mode"] == mode]
            assert [x["alpha"] for x in rows] == cfg["transport"]["weights"]
            assert metric["alpha"] == max(rows, key=criterion)["alpha"]
            out = np.load(folder / (mode+".npz"))
            keys = decode(mode, out["packet"])
            items = out["items"]
            if alg == "sid":
                prefix = sid[:, 0]*64 + sid[:, 1]
                valid_keys = prefix[items-1]
                targets = prefix[test["y"]-1]
                nitems = np.bincount(prefix, minlength=4096)[keys].sum(1)
            else:
                valid_keys = items-1
                targets = test["y"]-1
                nitems = np.full(len(items), keys.shape[1])
            assert (((valid_keys[..., None] == keys[:, None]).any(2)) | (items == 0)).all()
            assert (keys == targets[:, None]).any(1).sum() == metric["covered"]
            assert abs(metric["candidates_mean"] - nitems.mean()) < 1e-10
            ranked[mode] = verify(out, test, test["rt"], metric, scores, mode)
    contrasts = [(picked["sid"], picked["item"])]
    for tag in ("cloud", "edge"):
        for suffix in ("history", "realtime"):
            contrasts.append((f"sid_{tag}_{suffix}", f"item_{tag}_{suffix}"))
    for alg in ("sid", "item"):
        for tag in ("cloud", "edge"):
            contrasts.append((f"{alg}_{tag}_realtime", f"{alg}_{tag}_history"))
        contrasts.append((picked[alg], alg+"_edge_realtime"))
    diff = {a+"_minus_"+b: compare(scores[a], scores[b]) for a,b in contrasts}
    save_json(run / "comparison.json", dict(config=cfg, metrics=ranked, selected=picked,
              validation=protocols, training=training, costs=resources, paired=diff))
    print("AUDIT OK", json.dumps(picked))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
