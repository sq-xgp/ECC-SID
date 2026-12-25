"""Prepare a fresh, single-role recommendation experiment on frozen samples."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from .datasets import read_mapping
from .preprocess import sha256, save_json
from .rec_data import add_digit


def attach_sid(out, cfg, rq, names):
    source = rq / "export_recon"
    meta = read_mapping(source / "summary.json")
    for filename in ("sid.npy", "item_sid.csv"):
        if sha256(source / filename) != meta["files"][filename]:
            raise ValueError("invalid export")
    if sha256(rq / "best_recon.pt") != meta["checkpoint_sha256"]:
        raise ValueError("checkpoint mismatch")
    with (source / "item_sid.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        if [row[1] for row in reader] != names or len(names) != cfg["items"]:
            raise ValueError("catalog mismatch")
    codes = np.load(source / "sid.npy")
    if codes.shape != (len(names), 4) or meta["sizes"] != [64]*4 or codes.max() >= 64:
        raise ValueError("expected four 64-way digits")
    width = max(22, meta["stats"]["largest"])
    paths, counts = add_digit(codes.tolist(), names, width)
    full = np.array(paths, dtype=np.min_scalar_type(max(width, 64)-1))
    if width == 22 and not np.array_equal(full, np.load(source / "sid_d22.npy")):
        raise ValueError("inconsistent disambiguation")
    np.save(out / "sid.npy", full)
    np.save(out / "multiplicity.npy", np.array([counts[tuple(row)] for row in codes]))
    digest = sha256(out / "sid.npy")
    save_json(out / "sid.json", dict(sha256=digest, stats=meta["stats"]))
    cfg.update(source_sid=str(source), rq_run=str(rq), rq_epoch=meta["epoch"],
               rq_sha256=meta["checkpoint_sha256"], rq_checkpoint="best_recon.pt",
               sid_sha256=digest, sizes=[64]*4+[width])


def prepare(src, out, kind, precision, rq=None):
    cfg = read_mapping(src / "config.json")
    cfg["only_kind"] = kind
    cfg[kind]["precision"] = precision
    for key in ("transport", "reused_checkpoint", "checkpoint_sha256"):
        cfg.pop(key, None)
    out.mkdir(parents=True, exist_ok=False)
    for f in ("train.npz", "validation.npz", "test.npz"):
        shutil.copyfile(src / f, out / f)
    if cfg["representation"] == "sid":
        names = json.loads((src / "asins.json").read_text())
        save_json(out / "asins.json", names)
        attach_sid(out, cfg, rq, names)
    elif rq:
        raise ValueError("no RQ in an item run")
    save_json(out / "config.json", cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kind", choices=["cloud", "edge"], required=True)
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], required=True)
    p.add_argument("--rq", type=Path)
    prepare(**vars(p.parse_args()))
