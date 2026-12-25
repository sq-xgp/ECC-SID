"""Teacher-forced diagnostics and ranked-item metrics on the full catalog."""
import json
from pathlib import Path
import numpy as np
import torch

from .datasets import read_mapping
from .preprocess import sha256, save_json
from .rec_model import Generator, ItemModel


def load_model(run, kind, qwen, init=True):
    cfg = read_mapping(run / "config.json")
    if cfg.get("representation") == "item":
        return cfg, ItemModel(cfg, kind, qwen, pretrained=init).cuda()
    meta = read_mapping(run / "sid.json")
    if "k5" in cfg:
        from .sid_table import catalog_hash
        if (cfg["k5"] != cfg["sizes"][-1] or meta["sha256"] != cfg["sid_sha256"] or
                any(meta[k] != cfg[k] for k in ("sizes", "k5", "rq_sha256", "catalog_sha256")) or
                catalog_hash(json.loads((run / "original_ids.json").read_text())) != cfg["catalog_sha256"]):
            raise ValueError("frozen SID mapping changed")
    if sha256(run / "sid.npy") != meta["sha256"]:
        raise ValueError("unexpected SID table")
    model = Generator(cfg, kind, qwen, np.load(run / "sid.npy"), pretrained=init).cuda()
    return cfg, model


def data(run, split, rt=False):
    with np.load(run / (split + ".npz")) as z:
        return tuple(torch.as_tensor(z[k], device="cuda", dtype=torch.long)
                     for k in ("rt" if rt else "h", "y", "u"))


def ranking(rank):
    out = {"samples": len(rank)}
    if len(rank) == 0:
        return out
    for k in (5, 10, 20):
        hit = (rank > 0) & (rank <= k)
        out[f"hr{k}"] = float(hit.mean())
        out[f"ndcg{k}"] = float((hit / np.log2(1 + rank.clip(min=1))).mean())
    out["mrr10"] = float((((rank > 0) & (rank <= 10)) / rank.clip(min=1)).mean())
    out["mrr20"] = float(((rank > 0) / rank.clip(min=1)).mean())
    return out


def clean(ids, hist):
    seen = (ids[:, :, None] == hist[:, None]).any(dim=2)
    # Remove known items after decoding. Do not fetch replacements.
    return ids.masked_fill(seen, 0).gather(1, seen.int().argsort(dim=1, stable=True))


def precision(model):
    if model.precision not in ("bf16", "fp16", "fp32"):
        raise ValueError("expected bf16, fp16 or fp32")
    dtype = torch.float16 if model.precision == "fp16" else torch.bfloat16
    return torch.autocast("cuda", dtype=dtype, enabled=model.precision != "fp32")


@torch.inference_mode()
def evaluate(model, cfg, dataset, run, name=None):
    model.eval()
    hist, y, users = dataset
    results, losses, correct = [], [], []
    with precision(model):
        for h, target in zip(hist.split(cfg["eval_batch"]), y.split(cfg["eval_batch"])):
            nll, logits = model(h, target)
            is_item = isinstance(model, ItemModel)
            labels = (target - 1)[:, None] if is_item else model.codes[target]
            losses.append(nll)
            correct.append(torch.stack([l.argmax(-1) == labels[:, j]
                                        for j, l in enumerate(logits)], dim=1))
            if is_item:
                ids = logits[0].argsort(dim=1, descending=True, stable=True)[:, :cfg["topk"]] + 1
            else:
                ids = model.beam(h, cfg["beam"])
            results.append(clean(ids, h)[:, :cfg["topk"]])
    items = torch.cat(results).cpu().numpy()
    target = y.cpu().numpy()
    match = items == target[:, None]
    rank = np.where(match.any(1), match.argmax(1) + 1, 0)
    nll = torch.cat(losses).cpu().numpy().astype(np.float64)
    acc = torch.cat(correct).cpu().numpy()
    if not np.isfinite(nll).all() or (items < 0).any():
        raise ValueError("invalid evaluation")
    metrics = dict(**ranking(rank), loss=float(nll.mean()), nll_by_digit=nll.mean(0).tolist(),
                   teacher_acc=acc.mean(0).tolist(), teacher_prefix=acc.cumprod(1).mean(0).tolist(),
                   short=int((items[:, -1] == 0).sum()))
    if name:
        if not is_item:
            coll = np.load(run / "multiplicity.npy")[target - 1] > 1
            metrics.update(ambiguous=ranking(rank[coll]), unique=ranking(rank[~coll]),
                       ambiguous_fifth_acc=float(acc[coll, -1].mean()) if coll.any() else None)
        np.savez_compressed(run / f"{name}.npz", user=users.cpu().numpy(), target=target,
                            rank=rank, items=items)
    return metrics


def check_checkpoint(saved, cfg, kind):
    original = saved["config"]
    if saved["kind"] != kind:
        raise ValueError("wrong model side")
    if original == cfg:
        return
    # Only an audited, fixed-split test view may reuse a prior Beauty checkpoint.
    if "reused_checkpoint" not in cfg or cfg["dataset"] != "beauty":
        raise ValueError("wrong checkpoint")
    if cfg["reused_checkpoint"][kind] != saved["epoch"]:
        raise ValueError("wrong selection")
    for key, value in original.items():
        if key == "realtime":
            continue
        expected = cfg[key]
        if key in ("edge", "cloud") and "sid_lr" in value:
            value = value.copy()
            value["embedding_lr"] = value.pop("sid_lr")
        if expected != value:
            raise ValueError(f"incompatible checkpoint: {key}")
    if original.get("representation", "sid") != cfg["representation"]:
        raise ValueError("wrong representation")


def test_pair(run, qwen, kind):
    cfg, model = load_model(run, kind, qwen, init=False)
    file = run / kind / "best_ndcg5.pt"
    saved = torch.load(file, map_location="cpu", weights_only=True)
    check_checkpoint(saved, cfg, kind)
    if "reused_checkpoint" in cfg and sha256(file) != cfg["checkpoint_sha256"][kind]:
        raise ValueError("unexpected checkpoint digest")
    model.load_state_dict(saved["model"])
    result = {"epoch": saved["epoch"], "sha256": sha256(file), "validation": saved["val"]}
    del saved
    for group, rt in [("history", False), ("realtime", True)]:
        result[group] = evaluate(model, cfg, data(run, "test", rt), run, kind + "_" + group)
        print(kind, group, result[group], flush=True)
    if (run / "views.json").exists():
        hashes = read_mapping(run / "views.json")
        for key, digest in hashes.items():
            path = run / ("rt2.npy" if key == "rt2" else key)
            if sha256(path) != digest:
                raise ValueError("view files changed")
        _, target, user = data(run, "test")
        history = torch.as_tensor(np.load(run / "rt2.npy"), device=target.device, dtype=torch.long)
        result["realtime2"] = evaluate(model, cfg, (history, target, user), run, kind + "_realtime2")
        print(kind, "realtime2", result["realtime2"], flush=True)
    save_json(run / f"{kind}_results.json", result)


def wait_for_free_card(run):
    """Recheck after training. Keep parallel test workers on distinct idle cards."""
    import os
    import subprocess
    import time

    allowed = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not allowed.isdigit() or "representation" not in read_mapping(run / "config.json"):
        return None
    peak = int(os.environ.get("ECC_SID_PEAK_MIB", "0"))
    while True:
        if peak > 0:
            free = int(subprocess.check_output(["nvidia-smi", "-i", allowed,
                "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
            if free >= peak + 15 * 1024:
                return allowed
            print("Waiting for GPU memory", allowed, free, flush=True)
            time.sleep(15)
            continue
        card = subprocess.check_output(["nvidia-smi", "-i", allowed,
                "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True)
        used, busy = map(int, card.strip().split(","))
        if used < 64 and busy == 0:
            pids = subprocess.check_output(["nvidia-smi", "-i", allowed,
                    "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
            if not pids.strip():
                return allowed
        print("Waiting for idle GPU", allowed, flush=True)
        time.sleep(30)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--kind", choices=["edge", "cloud"], required=True)
    args = p.parse_args()
    wait_for_free_card(args.run)
    torch.set_float32_matmul_precision("highest")
    only = read_mapping(args.run / "config.json").get("only_kind")
    if only and only != args.kind:
        raise ValueError("wrong role for this single-model run")
    for role in ([only] if only else ["edge", "cloud"]):
        if not (args.run / role / "done.json").exists():
            raise RuntimeError("all requested models must finish before testing")
    test_pair(args.run, args.qwen, args.kind)
