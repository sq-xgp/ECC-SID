"""Export audited residual codes without changing any learned digit."""
import argparse
import csv
from pathlib import Path

from .datasets import ROOT, read_mapping
from .preprocess import sha256, save_json
from .rec_data import add_digit
from .rq_metrics import catalog_stats, codebook_sizes


def export(run, key, device, root=ROOT):
    import numpy as np
    import torch
    from .rq_train import build, load_checkpoint

    cfg = read_mapping(run / "config.json")
    catalog = root / cfg["preprocessed"]
    manifest = read_mapping(catalog / "manifest.json")
    if sha256(catalog / "items.json") != manifest["output_sha256"]["items.json"]:
        raise ValueError("item order changed")
    if sha256(catalog / "manifest.json") != read_mapping(run / "input.json")["source_hash"]:
        raise ValueError("data snapshot changed")
    report = read_mapping(run / "report.json")["checkpoints"][key]
    path = run / f"best_{key}.pt"
    assert sha256(path) == report["sha256"]
    s = load_checkpoint(path)
    assert s["config"] == cfg and s["epoch"] == report["epoch"]
    if sha256(run / "embedding.npy") != read_mapping(run / "embedding.json")["sha256"]:
        raise ValueError("changed content vectors")
    x = torch.from_numpy(np.load(run / "embedding.npy")).to(device)
    model = build(cfg, device)
    model.load_state_dict(s["model"])
    model.requires_grad_(False).eval()
    with torch.inference_mode():
        codes = torch.cat([model(b).codebook_indices for b in x.split(cfg["eval_batch_size"])])
    sizes = codebook_sizes(cfg["rq"])
    a = codes.cpu().numpy()
    stats = catalog_stats(a, sizes)
    for field in ("unique_sid", "unique_prefix", "affected", "largest", "usage"):
        if stats[field] != report["full_catalog"][field]:
            raise ValueError(f"catalog differs on {field}, use original evaluation device")
    items = read_mapping(catalog / "items.json")
    names = sorted(items, key=items.get)
    assert [items[name] for name in names] == list(range(1, len(a)+1))
    out = run / f"export_{key}"
    out.mkdir(exist_ok=False)
    dtype = np.min_scalar_type(max(sizes)-1)
    np.save(out / "sid.npy", a.astype(dtype))
    with (out / "item_sid.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "news_id" if cfg["dataset"] == "mind_small" else "asin"] + [f"s{i+1}" for i in range(len(sizes))])
        for i, (asin, row) in enumerate(zip(names, a), 1):
            writer.writerow([i, asin, *row.tolist()])
    # Preserve the four semantic codes separately, including identical tuples.
    # Export a compatible auxiliary table only if the existing 22-way head can represent it.
    if len(sizes) == 4 and stats["largest"] <= 22:
        unique, _ = add_digit(a.tolist(), names, 22)
        np.save(out / "sid_d22.npy", np.asarray(unique, dtype=np.min_scalar_type(max(22, *sizes)-1)))
    summary = dict(checkpoint=path.name, checkpoint_sha256=report["sha256"], epoch=s["epoch"],
                   sizes=sizes, stats=stats, files={p.name: sha256(p) for p in out.iterdir()})
    save_json(out / "summary.json", summary)
    print(key, s["epoch"], stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--key", choices=["loss", "recon", "collision", "all"], default="recon")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for k in (["loss", "recon", "collision"] if args.key == "all" else [args.key]):
        export(args.run, k, args.device, args.root)
