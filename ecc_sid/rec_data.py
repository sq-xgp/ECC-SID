"""Prepare only the approved standalone recommendation experiments."""
import argparse
from collections import Counter
from pathlib import Path

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256


def add_digit(paths, asins, size):
    counts = Counter()
    result = [None] * len(paths)
    for i in sorted(range(len(paths)), key=asins.__getitem__):
        key = tuple(paths[i])
        if counts[key] >= size:
            raise ValueError("ambiguity digit overflows")
        result[i] = (*key, counts[key])
        counts[key] += 1
    if len(set(result)) != len(paths):
        raise ValueError("duplicate complete IDs")
    return result, counts


def prepare(root, run, cfg):
    import numpy as np
    import pyarrow.parquet as pq

    d = root / cfg["data"]
    manifest = read_mapping(d / "manifest.json")
    for key in ("train.parquet", "validation.parquet", "test.parquet", "items.json"):
        if sha256(d / key) != manifest["output_sha256"][key]:
            raise ValueError(key)
    names = read_mapping(d / "items.json")
    asins = sorted(names, key=names.get)
    if [names[a] for a in asins] != list(range(1, len(names) + 1)):
        raise ValueError("noncontiguous IDs")
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / "config.json", cfg)
    if cfg.get("representation") != "item":
        save_json(run / "asins.json", asins)
    r = cfg["realtime"]
    split = manifest["config"]
    if split.get("test_length", split.get("realtime_length")) != 2 or r not in (1, 2):
        raise ValueError("Beauty requires leave-three with one or two visible events")
    n_train = 109050
    for split, n in zip(("train", "validation", "test"), (n_train, 22363, 22363)):
        t = pq.read_table(d / f"{split}.parquet")
        hist = "cloud_history" if split == "test" else "history"
        h = np.array(t[hist].to_pylist(), dtype=np.int32)
        y = np.asarray(t["target"], dtype=np.int32)
        u = np.asarray(t["user_id"], dtype=np.int32)
        assert h.shape == (n, cfg["history"]) and (h[:, -1] > 0).all()
        assert (y > 0).all() and not (y[:, None] == h).any()
        extra = {}
        if split != "train":
            assert len(set(u)) == n
        if split == "test":
            live = np.asarray(t["realtime_items"].to_pylist(), dtype=np.int32)
            rt = np.asarray(t["edge_history"].to_pylist(), dtype=np.int32)
            assert live.shape == (n, 2) and np.array_equal(live[:, 0], v)
            assert np.array_equal(u, vu) and np.array_equal(h, vh)
            assert np.array_equal(rt, np.column_stack((h, live))[:, -cfg["history"]:])
            assert not (rt == y[:, None]).any()
            extra["rt"] = np.column_stack((h, live[:, :r]))[:, -cfg["history"]:]
            if r == 1:
                assert not (extra["rt"] == live[:, 1:2]).any()
        if split == "validation":
            v, vu, vh = y, u, h
        np.savez(run / f"{split}.npz", h=h, y=y, u=u, **extra)
        print(split, n)


def encode(root, run, cfg):
    import torch
    import numpy as np
    from .rq_train import build, load_checkpoint
    rq = root / cfg["rq_run"]
    weight = rq / cfg["rq_checkpoint"]
    if sha256(weight) != cfg["rq_sha256"]:
        raise ValueError("wrong RQ checkpoint")
    if sha256(rq / "embedding.npy") != read_mapping(rq / "embedding.json")["sha256"]:
        raise ValueError("wrong content vectors")
    if read_mapping(rq / "input.json")["source_hash"] != sha256(root / cfg["data"] / "manifest.json"):
        raise ValueError("wrong item mapping")
    saved = load_checkpoint(weight)
    assert saved["epoch"] == cfg["rq_epoch"]
    net = build(saved["config"], "cuda")
    net.load_state_dict(saved["model"])
    net.eval().requires_grad_(False)
    x = torch.from_numpy(np.load(rq / "embedding.npy")).cuda()
    with torch.no_grad():
        original = torch.cat([net(xb).codebook_indices for xb in x.split(1024)]).cpu().tolist()
    import json
    asins = json.loads((run / "asins.json").read_text())
    assert len(asins) == len(original) == 12101
    paths, counts = add_digit(original, asins, cfg["sizes"][-1])
    sid = np.asarray(paths, dtype=np.int32)
    assert (sid >= 0).all() and (sid < np.asarray(cfg["sizes"])).all()
    freq = np.asarray([counts[tuple(p)] for p in original], dtype=np.int32)
    assert len(counts) == 11801 and max(counts.values()) == 22 and (freq > 1).sum() == 527
    np.save(run / "sid.npy", sid)
    np.save(run / "multiplicity.npy", freq)
    stats = dict(unique=len(set(paths)), semantic_unique=len(counts), affected=int((freq > 1).sum()),
                 max_group=max(counts.values()), fifth=np.bincount(sid[:, -1]).tolist(),
                 sizes=cfg["sizes"], sha256=sha256(run / "sid.npy"))
    save_json(run / "sid.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "encode"])
    p.add_argument("run", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.run, read_mapping(ROOT / "configs/recommend/beauty.json"))
    else:
        encode(args.root, args.run, read_mapping(args.run / "config.json"))
