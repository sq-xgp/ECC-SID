"""Audit the two validation traces and four standalone result files."""
import argparse
import math
from pathlib import Path
import numpy as np

from .datasets import read_mapping
from .preprocess import save_json, sha256


def validation_trace(folder, cfg):
    done = read_mapping(folder / "done.json")
    history, best, stale = [], {}, 0
    for epoch in range(1, done["epoch"] + 1):
        row = read_mapping(folder / f"epoch_{epoch:04d}.json")
        changed = []
        assert row["epoch"] == epoch and row["step"] == epoch * math.ceil(109050 / cfg["batch"])
        for k, sign in [("loss", -1), ("ndcg5", 1)]:
            v = row["val"][k]
            assert np.isfinite(v)
            if k not in best or sign * v > sign * best[k]["value"]:
                changed.append(k)
                best[k] = dict(epoch=epoch, value=v)
        stale = 0 if changed else stale + 1
        assert best == row["best"] and stale == row["stale"] and row["improved"] == changed
        assert stale < cfg["patience"] or epoch == done["epoch"]
        history.append(row)
    assert stale == cfg["patience"] and best == done["best"]
    return history


def values(ranks):
    scores = {}
    for k in [5, 10, 20]:
        hit = (ranks > 0) & (ranks <= k)
        scores[f"hr{k}"] = hit.astype(float)
        scores[f"ndcg{k}"] = np.where(hit, 1 / np.log2(ranks.clip(min=1) + 1), 0.)
    scores["mrr10"] = np.where((ranks > 0) & (ranks <= 10), 1 / ranks.clip(min=1), 0.)
    scores["mrr20"] = np.where(ranks > 0, 1 / ranks.clip(min=1), 0.)
    return scores


def compare(a, b):
    # Paired differences, with normal-approximation confidence intervals across users.
    result = {}
    for key in a:
        delta = a[key] - b[key]
        diff = delta.mean()
        margin = 1.96 * delta.std(ddof=1) / math.sqrt(len(delta))
        result[key] = dict(delta=float(diff), low=float(diff-margin), high=float(diff+margin))
    return result


def report(run):
    cfg = read_mapping(run / "config.json")
    test = np.load(run / "test.npz")
    n = len(test["u"])
    assert n == len(np.unique(test["u"])) == 22363
    sid = np.load(run / "sid.npy")
    assert sid.shape == (12101, 5) and len(np.unique(sid, axis=0)) == len(sid)
    collision = np.load(run / "multiplicity.npy")[test["y"] - 1] > 1
    results, scores, epochs = {}, {}, {}
    for kind in ["cloud", "edge"]:
        epochs[kind] = validation_trace(run / kind, cfg)
        summary = read_mapping(run / f"{kind}_results.json")
        e = summary["epoch"]
        assert e == epochs[kind][-1]["best"]["ndcg5"]["epoch"]
        assert summary["validation"] == epochs[kind][e - 1]["val"]
        assert sha256(run / kind / "best_ndcg5.pt") == summary["sha256"]
        for mode, field in [("history", "h"), ("realtime", "rt")]:
            key = kind + "_" + mode
            out = np.load(run / (key + ".npz"))
            assert np.array_equal(out["user"], test["u"]) and np.array_equal(out["target"], test["y"])
            ids = out["items"]
            assert ids.shape == (n, 20) and ids.min() >= 0 and ids.max() <= len(sid)
            assert not ((ids[:, :-1] == 0) & (ids[:, 1:] > 0)).any()
            assert all(len(set(row[row > 0])) == (row > 0).sum() for row in ids)
            assert not ((ids[:, :, None] == test[field][:, None]) & (ids[:, :, None] > 0)).any()
            ranks = ((ids == test["y"][:, None]) * np.arange(1, 21)).sum(1)
            assert np.array_equal(ranks, out["rank"])
            scores[key] = values(ranks)
            for name, v in scores[key].items():
                if name == "mrr10" and name not in summary[mode]:
                    continue
                for group, mask in [("ambiguous", collision), ("unique", ~collision)]:
                    if not mask.any():
                        continue
                    assert abs(v[mask].mean() - summary[mode][group][name]) < 1e-10
                assert abs(v.mean() - summary[mode][name]) < 1e-10
            assert summary[mode]["short"] == int((ids[:, -1] == 0).sum())
            results[key] = dict(epoch=e, **summary[mode])
    pairs = [("cloud_realtime", "cloud_history"), ("edge_realtime", "edge_history"),
             ("cloud_history", "edge_history"), ("cloud_realtime", "edge_realtime"),
             ("edge_realtime", "cloud_history")]
    comparisons = {a + "_minus_" + b: compare(scores[a], scores[b]) for a, b in pairs}
    save_json(run / "overview.json", dict(results=results, paired=comparisons, training=epochs))
    print("Verified all four groups and early stopping.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    report(p.parse_args().run)
