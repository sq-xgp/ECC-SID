"""Make matched H, RT1, RT2 views from the same frozen Beauty leave-three catalog."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256
from .rec_variant import attach_sid


def verify_views(test, validation, full):
    for key in ("u", "h", "y"):
        np.testing.assert_array_equal(test[key], full[key])
    for key in ("u", "h"):
        np.testing.assert_array_equal(test[key], validation[key])
    h, one, two = test["h"], test["rt"], full["rt"]
    np.testing.assert_array_equal(one, np.column_stack((h[:, 1:], validation["y"])))
    np.testing.assert_array_equal(two[:, :-1], one[:, 1:])
    if (one == two[:, -1:]).any() or any((z == test["y"][:, None]).any() for z in (h, one, two)):
        raise ValueError("hidden test item in visible history")
    return two


def prepare(run, rq, root=ROOT):
    src = run / "sid"
    cfg = read_mapping(src / "config.json")
    old = root / cfg["source_sid"]
    if cfg["dataset"] != "beauty" or cfg["realtime"] != 1 or not cfg.get("reused_checkpoint"):
        raise ValueError("prepare the leave-three comparison with --reuse-sid first")
    with np.load(src / "test.npz") as t, np.load(src / "validation.npz") as v, np.load(old / "test.npz") as full:
        two = verify_views(t, v, full)
        assert two.shape == (22363, 20)
    export = read_mapping(rq / "export_recon/summary.json")
    if export["epoch"] != 323 or export["checkpoint"] != "best_recon.pt":
        raise ValueError("expected frozen SBERT epoch 323")
    out = run / "sbert"
    out.mkdir(exist_ok=False)
    for name in ("train.npz", "validation.npz", "test.npz", "asins.json"):
        shutil.copyfile(src / name, out / name)
    for key in ("reused_checkpoint", "checkpoint_sha256", "transport"):
        cfg.pop(key, None)
    attach_sid(out, cfg, rq, json.loads((out / "asins.json").read_text()))
    if cfg["sizes"] != export["sizes"] + [export["stats"]["largest"]]:
        raise ValueError("unexpected disambiguation width")
    save_json(out / "config.json", cfg)
    names = ("train.npz", "validation.npz", "test.npz")
    hashes = {name: sha256(src / name) for name in names}
    for name in ("sid", "item", "sbert"):
        folder = run / name
        variant = read_mapping(folder / "config.json")
        for k in ("cloud", "edge", "seed", "batch", "eval_batch", "beam", "topk", "warmup",
                  "clip", "patience", "adamw", "history", "items", "qwen_sha256", "data"):
            if variant[k] != cfg[k]:
                raise ValueError(f"{name} differs on {k}")
        if any(sha256(folder / f) != hashes[f] for f in names):
            raise ValueError("sample mismatch")
        np.save(folder / "rt2.npy", two)
        save_json(folder / "views.json", dict(**hashes, rt2=sha256(folder / "rt2.npy")))
    print("Verified shared samples / parameters and SBERT", cfg["rq_epoch"], cfg["sizes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--rq", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    prepare(**vars(p.parse_args()))
