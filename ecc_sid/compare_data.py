"""Create two distinct run folders with identical sequence samples."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import pyarrow.parquet as pq

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256
from .rec_data import prepare
from .sequences import padded


def build(root, run, config):
    cfg = read_mapping(config)
    r = cfg["realtime"]
    cfg["data"] = f"data/processed/beauty/leave_last{r+1}_rt{r}"
    source = root / cfg["data"]
    manifest = read_mapping(source / "manifest.json")
    if sha256(source / "interactions.parquet") != manifest["output_sha256"]["interactions.parquet"]:
        raise ValueError("data changed")
    # Simulate stale cloud context for validation only. Regular validation for early stopping
    # always uses the full training history on both sides.
    events = pq.read_table(source / "interactions.parquet", columns=["user_id", "item_id"],
                           filters=[("split", "=", "train")])
    by_user = {}
    for u, i in zip(*[events[k].to_pylist() for k in events.column_names]):
        by_user.setdefault(u, []).append(i)
    for role in ["item", "sid"]:
        path = run / role
        c = dict(cfg, representation=role)
        if role == "item":
            for k in ["rq_run", "rq_checkpoint", "rq_epoch", "rq_sha256", "sizes", "source_sid",
                      "sid_sha256"]:
                del c[k]
        prepare(root, path, c)
        val = np.load(path / "validation.npz")
        width = c["history"]
        h = [by_user[u] for u in val["u"]]
        assert all(len(seq) > r for seq in h)
        assert np.array_equal(val["h"], [padded(seq, width) for seq in h])
        np.save(path / "validation_stale.npy",
                np.array([padded(seq[:-r], width) for seq in h], dtype=np.int32))
    previous = root / cfg["source_sid"]
    assert sha256(source / "items.json") == sha256(root / read_mapping(previous / "config.json")["data"]
                                                     / "items.json")
    assert sha256(previous / "sid.npy") == cfg["sid_sha256"]
    assert read_mapping(previous / "config.json")["rq_sha256"] == cfg["rq_sha256"]
    for key in ["sid.json", "sid.npy", "multiplicity.npy"]:
        shutil.copyfile(previous / key, run / "sid" / key)
    for name in ["train.npz", "validation.npz", "test.npz", "validation_stale.npy"]:
        if sha256(run / "sid" / name) != sha256(run / "item" / name):
            raise ValueError(f"different input {name}")
    old = np.load(previous / "test.npz")
    new = np.load(run / "item/test.npz")
    assert np.array_equal(old["u"], new["u"]) and np.array_equal(old["y"], new["y"])
    assert np.array_equal(old["rt"], new["rt"])
    save_json(run / "config.json", cfg)
    print("sample alignment and SID provenance OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "configs/recommend/beauty_compare.json")
    a = p.parse_args()
    build(a.root, a.run, a.config)
