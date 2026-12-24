"""Produce a local, ordered content table and seen-item list without test labels."""
import argparse
from pathlib import Path

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256


def content(row, fields):
    values = dict(row)
    cats = (cat for path in row["categories"] or [] for cat in path)
    values["categories"] = " ".join(dict.fromkeys(cats))
    return " ".join(" ".join(values[key] or "" for key in fields).split())


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rqvae/beauty.json")
    args = parser.parse_args()
    cfg = read_mapping(args.config)
    source = ROOT / cfg["preprocessed"]
    manifest = read_mapping(source / "manifest.json")
    for name in ("interactions.parquet", "item_metadata.parquet"):
        if sha256(source / name) != manifest["output_sha256"][name]:
            raise ValueError(f"file checksum mismatch: {name}")
    rows = pq.read_table(source / "item_metadata.parquet").to_pylist()
    rows.sort(key=lambda r: r["item_id"])
    if [r["item_id"] for r in rows] != list(range(1, cfg["items"] + 1)):
        raise ValueError("non-contiguous item IDs")
    texts = [content(r, cfg["bert"]["fields"]) for r in rows]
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
