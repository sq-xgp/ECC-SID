"""Validation-only protocol selection, followed by frozen four-way and wire comparisons."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .compare_cost import bench
from .compare_wire import MODES, send, receive, unpack, layout
from .datasets import read_mapping
from .rec_eval import check_checkpoint, data, load_model, precision, ranking
from .preprocess import save_json, sha256


def restore(run, qwen, kind):
    cfg, model = load_model(run, kind, qwen, init=False)
    ckpt = run / kind / "best_ndcg5.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    stop = read_mapping(run / kind / "done.json")
    assert saved["epoch"] == stop["best"]["ndcg5"]["epoch"]
    check_checkpoint(saved, cfg, kind)
    model.load_state_dict(saved["model"], strict=True)
    print(run.name, kind, "epoch", saved["epoch"], flush=True)
    return model.eval().requires_grad_(False)


def datasets(run, split):
    h, y, u = data(run, split)
    if split == "test":
        rt, y2, u2 = data(run, split, rt=True)
        assert torch.equal(y, y2) and torch.equal(u, u2)
    else:
        rt = h
        h = torch.as_tensor(np.load(run / "validation_stale.npy"), device="cuda", dtype=torch.long)
    assert (h[:, -1] > 0).all() and not (y[:, None] == rt).any()
    return h, rt, y, u


def coverage(run, keys, target, mode, depth=2):
    if mode == "prefix20":
        paths = np.load(run / "sid.npy").astype(np.int64)
        prefixes = paths[:, :depth] @ (64 ** np.arange(depth-1, -1, -1))
        goal = prefixes[target - 1]
        sizes = np.bincount(prefixes, minlength=64**depth)
        counts = sizes[keys].sum(1)
        total_items = int(sizes[np.unique(keys)].sum())
    else:
        goal = target - 1
        counts = np.full(len(target), keys.shape[1])
        total_items = len(np.unique(keys))
    included = (keys == goal[:, None]).any(1)
    return dict(coverage=float(included.mean()), covered=int(included.sum()),
                catalog_unique=total_items, candidates_mean=float(counts.mean()),
                candidates_median=float(np.median(counts)), candidates_p95=float(np.percentile(counts, 95)))


def evaluate_wire(run, cloud, edge, cfg, inputs, mode, grid, split, *, pkt=None, dest=None):
    h, rt, y, u = inputs
    batch, t = cfg["eval_batch"], cfg["transport"]
    if pkt is None:
        with precision(cloud):
            pkt = torch.cat([send(cloud, x, mode, t) for x in h.split(batch)])
    assert pkt.shape == (len(h), t["budget_bytes"]) and pkt.dtype == torch.uint8
    keys = unpack(pkt, mode, t)[0].cpu().numpy()
    assert (np.diff(np.sort(keys, axis=1), axis=1) > 0).all()
    ids = y.cpu().numpy()
    stats = coverage(run, keys, ids, mode, t.get("prefix_depth", 2))
    variants = []
    with precision(edge):
        for alpha in grid:
            outputs = torch.cat([receive(edge, x, key, mode, alpha, cfg)
                                 for x, key in zip(rt.split(batch), pkt.split(batch))])
            items = outputs.cpu().numpy()
            assert (items >= 0).all() and (items <= cfg["items"]).all()
            rank = ((items == ids[:, None]) * np.arange(1, items.shape[1]+1)).sum(1)
            record = dict(mode=mode, alpha=alpha, **stats, **ranking(rank),
                          bytes=pkt.size(1), useful_bits=keys.shape[1]*sum(layout(mode, t)[1:]),
                          short=int((items[:, -1] == 0).sum()))
            variants.append(record)
            if split == "test":
                np.savez_compressed((dest or run) / f"{mode}.npz", user=u.cpu().numpy(), target=ids,
                                    packet=pkt.cpu().numpy(), items=items, rank=rank)
            print(split, mode, alpha, record["ndcg5"], record["coverage"], flush=True)
    return variants, pkt


def select(rows):
    # Deterministic ties: HR@10, then fewer useful bits, then smaller cloud weight.
    return max(rows, key=lambda v: (v["ndcg5"], v["hr10"], -v["useful_bits"], -v["alpha"]))


@torch.inference_mode()
def experiment(run, qwen, stage):
    cfg = read_mapping(run / "config.json")
    modes = MODES[cfg["representation"]]
    cloud, edge = (restore(run, qwen, role) for role in ("cloud", "edge"))
    if stage == "validate":
        validation = datasets(run, "validation")
        grid, weights = [], {}
        for mode in modes:
            rows, _ = evaluate_wire(run, cloud, edge, cfg, validation, mode,
                                    cfg["transport"]["weights"], "validation")
            grid.extend(rows)
            weights[mode] = select(rows)["alpha"]
        save_json(run / "locked.json", dict(winner=select(grid)["mode"], weights=weights,
                                             grid=grid, metric="ndcg5"))
        return
    lock = read_mapping(run / "locked.json")
    test = datasets(run, "test")
    results, packets = {}, {}
    for mode in modes:
        if stage == "test":
            rows, packets[mode] = evaluate_wire(run, cloud, edge, cfg, test, mode,
                                                [lock["weights"][mode]], "test")
            results[mode] = rows[0]
        else:
            pkt = np.load(run / f"{mode}.npz")["packet"]
            packets[mode] = torch.as_tensor(pkt, device="cuda")
    if stage == "test":
        save_json(run / "joint.json", dict(selected=lock["winner"], results=results,
                                            lock_sha256=sha256(run / "locked.json")))
    else:
        stats = bench(cloud, edge, cfg, test[0], test[1], packets, lock["weights"])
        save_json(run / "resources.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--stage", choices=["validate", "test", "bench"], required=True)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.stage != "validate":
        for sub in ("item", "sid"):
            assert (args.run / sub / "locked.json").exists()
    for sub in ("item", "sid"):
        experiment(args.run / sub, args.qwen, args.stage)
