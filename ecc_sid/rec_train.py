"""Full backbone fine-tuning or from-scratch edge training, validation only."""
import argparse
from pathlib import Path
import json
import math
import os
import time
import numpy as np
import torch

from .preprocess import save_json
from .datasets import read_mapping
from .rec_eval import data, evaluate, load_model, precision


def batches(lengths, size, seed):
    # Shuffle, then batch similar lengths inside local windows to reduce left padding.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lengths))
    full = len(perm) // size * size
    blocks = []
    for start in range(0, full, size * 16):
        ids = perm[start:min(full, start + size * 16)]
        ordered = ids[np.argsort(lengths[ids], kind="stable")]
        blocks.extend(ordered.reshape(-1, size))
    rng.shuffle(blocks)
    if full < len(perm):
        blocks.append(perm[full:])
    return [(ids, int(lengths[ids].max())) for ids in blocks]


def optimizer(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        assert param.requires_grad
        rates = cfg[model.kind]
        rate = (rates["backbone_lr"] if name.startswith("core.")
                else rates.get("embedding_lr", rates.get("sid_lr")))
        decay = 0.0 if param.ndim == 1 else cfg["adamw"]["weight_decay"]
        groups.setdefault((rate, decay), []).append(param)
    params = [dict(params=ps, lr=lr, peak=lr, weight_decay=wd)
              for (lr, wd), ps in groups.items()]
    return torch.optim.AdamW(params, fused=True, **cfg["adamw"])


def save(path, state, best=()):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    for key in best:
        link = path.parent / f"best_{key}.pt"
        tmp = link.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        os.link(path, tmp)
        tmp.replace(link)


def train_epoch(model, opt, scaler, cfg, train, lengths, epoch, step):
    model.train()
    h, y, _ = train
    schedule = batches(lengths, cfg["batch"], cfg["seed"] + epoch)
    order = torch.as_tensor(np.concatenate([idx for idx, _ in schedule]), device="cuda")
    total = torch.zeros((), device="cuda")
    start = time.monotonic()
    for j, (idx, width) in enumerate(schedule, 1):
        b = (j-1) * cfg["batch"]
        ids = order[b:b+len(idx)]
        step += 1
        for g in opt.param_groups:
            g["lr"] = g["peak"] * min(1.0, step / cfg["warmup"])
        # Retry the same examples at a lower scale on FP16 gradient overflow.
        for attempt in range(24):
            opt.zero_grad(set_to_none=True)
            with precision(model):
                loss = model(h[ids, -width:], y[ids])[0].mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"],
                                                  error_if_nonfinite=not scaler.is_enabled())
            if scaler.is_enabled() and not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite forward at {epoch=} {step=}")
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            print("retry", epoch, step, scaler.get_scale(), flush=True)
        else:
            raise FloatingPointError("repeated gradient overflow")
        total += loss.detach() * len(idx)
        if j in (1, 50, len(schedule)) or j % 250 == 0:
            print(epoch, j, len(schedule), "mean loss", round(total.item()/(b+len(idx)), 6),
                  "grad", round(norm.item(), 4), "seconds", round(time.monotonic()-start, 2),
                  "peak GB", round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
    return step, total.item()/len(lengths)


def main(run, qwen, kind, resume):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if (run / kind).is_symlink():
        raise ValueError("reused weights are evaluation only")
    torch.manual_seed(read_mapping(run / "config.json")["seed"])
    cfg, model = load_model(run, kind, qwen, init=not resume)
    print("precision", model.precision, "TF32", torch.backends.cuda.matmul.allow_tf32)
    print("parameters", kind, sum(p.numel() for p in model.parameters()), flush=True)
    train = data(run, "train")
    val = data(run, "validation")
    lengths = train[0].ne(0).sum(1).cpu().numpy()
    out = run / kind
    out.mkdir(exist_ok=bool(resume))
    opt = optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=model.precision == "fp16", init_scale=128.)
    epoch = step = stale = 0
    best = {}
    pending = False
    if resume:
        state = torch.load(out / resume, map_location="cpu", weights_only=True)
        if cfg != state["config"] or kind != state["kind"]:
            raise ValueError("configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        epoch, step, stale, best = (state[k] for k in ("epoch", "step", "stale", "best"))
        pending = "val" not in state
        train_loss = state["train_loss"]
        del state
    while stale < cfg["patience"]:
        started = time.monotonic()
        if not pending:
            epoch += 1
            step, train_loss = train_epoch(model, opt, scaler, cfg, train, lengths, epoch, step)
        state = dict(epoch=epoch, step=step, config=cfg, kind=kind, train_loss=train_loss,
                     best=best, stale=stale, cpu_rng=torch.get_rng_state(),
                     gpu_rng=torch.cuda.get_rng_state(), model=model.state_dict(),
                     optimizer=opt.state_dict(), scaler=scaler.state_dict())
        if not pending:
            save(out / "pre_validation.pt", state)
        pending = False
        metrics = evaluate(model, cfg, val, run)
        changed = []
        for key, sign in (("loss", -1), ("ndcg5", 1)):
            value = metrics[key]
            if not math.isfinite(value):
                raise ValueError(key)
            if key not in best or sign*value > sign*best[key]["value"]:
                best[key] = {"value": value, "epoch": epoch}
                changed.append(key)
        stale = 0 if changed else stale + 1
        state.update(val=metrics, stale=stale)
        save(out / "last.pt", state, changed)
        record = dict(epoch=epoch, step=step, train_loss=train_loss, val=metrics, best=best,
                      improved=changed, stale=stale, seconds=time.monotonic()-started)
        save_json(out / f"epoch_{epoch:04d}.json", record)
        print("VALIDATED", json.dumps(record), flush=True)
    save_json(out / "done.json", dict(epoch=epoch, step=step, stale=stale, best=best))
    print("EARLY STOP", epoch, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--kind", required=True, choices=["edge", "cloud"])
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--resume", choices=["pre_validation.pt", "last.pt"])
    a = p.parse_args()
    main(a.run, a.qwen, a.kind, a.resume)
