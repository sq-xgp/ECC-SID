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


def build(root, run, config, reuse_sid=False):
    cfg = read_mapping(config)
    previous = root / cfg["source_sid"]
    base = read_mapping(previous / "config.json")
    cfg["sizes"] = base["sizes"]
    r = cfg["realtime"]
    cfg["data"] = "data/processed/beauty/leave_last3_rt2"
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
        assert all(len(seq) >= r for seq in h)
        assert np.array_equal(val["h"], [padded(seq, width) for seq in h])
        np.save(path / "validation_stale.npy",
                np.array([padded(seq[:-r], width) for seq in h], dtype=np.int32))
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
    assert np.array_equal(old["h"], new["h"])
    for name in ("train.npz", "validation.npz"):
        with np.load(previous / name) as a, np.load(run / "item" / name) as b:
            for field in ("u", "h", "y"):
                np.testing.assert_array_equal(a[field], b[field])
    if r == 1:
        expected = np.column_stack((old["h"][:, 1:], val["y"]))
        assert not (expected == old["rt"][:, -1:]).any()
    else:
        expected = old["rt"]
    np.testing.assert_array_equal(expected, new["rt"])
    path = run / "sid"
    c = read_mapping(path / "config.json")
    if not reuse_sid:
        import json
        from .sid_table import freeze
        codes = np.load(previous / "sid.npy")[:, :4]
        names = json.loads((path / "asins.json").read_text())
        freeze(path, c, names, codes, base["sizes"][:4], cfg["rq_sha256"])
        cfg.update(sizes=c["sizes"], sid_sha256=c["sid_sha256"])
        save_json(path / "config.json", c)
    if reuse_sid:
        if "k5" in base:
            for key in ("k5", "catalog_sha256"):
                c[key] = cfg[key] = base[key]
            shutil.copyfile(previous / "original_ids.json", path / "original_ids.json")
        c["reused_checkpoint"], c["checkpoint_sha256"] = {}, {}
        for kind in ("cloud", "edge"):
            checkpoint = previous / kind / "best_ndcg5.pt"
            old_result = read_mapping(previous / (kind + "_results.json"))
            if sha256(checkpoint) != old_result["sha256"]:
                raise ValueError("SID weights changed")
            c["reused_checkpoint"][kind] = old_result["epoch"]
            c["checkpoint_sha256"][kind] = old_result["sha256"]
            (path / kind).symlink_to(checkpoint.parent.resolve(), target_is_directory=True)
        save_json(path / "config.json", c)
    save_json(run / "config.json", cfg)
    print("sample alignment and SID provenance OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "configs/recommend/beauty_compare.json")
    p.add_argument("--reuse-sid", action="store_true")
    a = p.parse_args()
    build(a.root, a.run, a.config, a.reuse_sid)
