"""Produce a local, ordered content table and seen-item list without test labels."""
import argparse
from pathlib import Path
import shutil

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256
from .rq_metrics import codebook_sizes


def reuse_inputs(previous, run, cfg):
    """Change codebook cardinalities without changing content, split, or optimizer."""
    old = read_mapping(previous / "config.json")
    meta = read_mapping(previous / "embedding.json")

    def fixed(config):
        rq = {k: v for k, v in config["rq"].items()
              if k not in ("codebook_sizes", "codebook_size", "num_quantizers")}
        return dict(config, rq=rq)

    if fixed(old) != fixed(cfg):
        raise ValueError("only codebook sizes may vary when reusing this run")
    for name, key in [("input.json", "input_sha256"), ("embedding.npy", "sha256"),
                      ("config.json", "config_sha256")]:
        if sha256(previous / name) != meta[key]:
            raise ValueError(f"prior run hash mismatch for {name}")
    run.mkdir(parents=True, exist_ok=False)
    for name in ("input.json", "embedding.npy", "rq_split.json"):
        shutil.copyfile(previous / name, run / name)
    save_json(run / "config.json", cfg)
    meta.update(config_sha256=sha256(run / "config.json"),
                source_config_sha256=meta["config_sha256"])
    save_json(run / "embedding.json", meta)


def text_encoder(cfg):
    """Accept the original BERT configs and new named Hugging Face encoders."""
    if ("text_encoder" in cfg) == ("bert" in cfg):
        raise ValueError("specify exactly one text encoder")
    return cfg.get("text_encoder", cfg.get("bert"))


def content(row, fields):
    values = dict(row)
    cats = (cat for path in row["categories"] or [] for cat in path)
    values["categories"] = " ".join(dict.fromkeys(cats))
    return " ".join(" ".join(values[key] or "" for key in fields).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rqvae/beauty.json")
    parser.add_argument("--reuse-from", type=Path)
    args = parser.parse_args()
    cfg = read_mapping(args.config)
    codebook_sizes(cfg["rq"])
    if args.reuse_from:
        reuse_inputs(args.reuse_from, args.run, cfg)
        return
    import pyarrow.parquet as pq
    source = ROOT / cfg["preprocessed"]
    manifest = read_mapping(source / "manifest.json")
    for name in ("interactions.parquet", "item_metadata.parquet"):
        if sha256(source / name) != manifest["output_sha256"][name]:
            raise ValueError(f"file checksum mismatch: {name}")
    rows = pq.read_table(source / "item_metadata.parquet").to_pylist()
    rows.sort(key=lambda r: r["item_id"])
    if [r["item_id"] for r in rows] != list(range(1, cfg["items"] + 1)):
        raise ValueError("non-contiguous item IDs")
    texts = [content(r, text_encoder(cfg)["fields"]) for r in rows]
    items = pq.read_table(source / "interactions.parquet", columns=["item_id"],
                          filters=[("split", "=", "train")])
    seen = sorted(set(items["item_id"].to_pylist()))
    if (not all(texts) or len(seen) != cfg["seen_items"]
            or min(seen) < 1 or max(seen) > len(texts)):
        raise ValueError("unexpected item snapshot or empty text")
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / "config.json").exists():
        raise FileExistsError("use a fresh run directory")
    save_json(args.run / "input.json", dict(texts=texts, seen=seen,
                                            source_hash=sha256(source / "manifest.json")))
    save_json(args.run / "config.json", cfg)
    print("Content rows", len(texts), "train-period items", len(seen), flush=True)


if __name__ == "__main__":
    main()
