"""Train and audit the Beauty RQ-VAE. No interaction targets are fitted here."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from autoencoders import ResidualQuantizedAutoencoderConfig, ResidualQuantizedAutoencoderModel
from autoencoders.data.base import TensorSpec
from autoencoders.function import kmeans_cluster_centers

from .datasets import read_mapping
from .preprocess import save_json, sha256
from .rq_data import text_encoder
from .rq_metrics import MONITORS, catalog_stats, codebook_sizes, update_bests


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        if i:
            layers.append(nn.GELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class MixedSizeRQ(ResidualQuantizedAutoencoderModel):
    """Use library quantization and loss with unequal gradient-trained tables."""
    def __init__(self, sizes, **kwargs):
        super().__init__(**kwargs)
        if self.config.use_ema_codebook or self.config.dead_code_reset or not self.config.kmeans_init:
            raise ValueError("mixed sizes require K-Means and gradient-only codebooks")
        self.codebooks = nn.ModuleList(nn.Embedding(k, self.config.latent_dim) for k in sizes)

    @torch.no_grad()
    def initialize_codebooks(self, encoded):
        residual = encoded.reshape(-1, self.config.latent_dim)
        for i, table in enumerate(self.codebooks):
            centers = kmeans_cluster_centers(residual, table.num_embeddings, self.config.kmeans_iters)
            table.weight.copy_(centers)
            dist = (residual.square().sum(-1, keepdim=True) - 2 * residual @ centers.T
                    + centers.square().sum(-1))
            residual = residual - centers[self.assign_codebook_indices_for_slot(dist, slot=i)]


def build(cfg, device):
    params = cfg["rq"].copy()
    sizes = codebook_sizes(params)
    params.pop("codebook_sizes", None)
    params.update(num_quantizers=len(sizes), codebook_size=max(sizes))
    rq = ResidualQuantizedAutoencoderConfig(**params)
    d = text_encoder(cfg)["dimension"]
    dims = [d, *cfg["hidden_dims"], rq.latent_dim]
    encoder = nn.Sequential(mlp(dims), nn.LayerNorm(rq.latent_dim))
    kwargs = dict(config=rq, sample_spec=TensorSpec(shape=(d,)), encoder=encoder,
                  decoder=mlp(dims[::-1]))
    if len(set(sizes)) == 1:
        return ResidualQuantizedAutoencoderModel(**kwargs).to(device)
    return MixedSizeRQ(sizes, **kwargs).to(device)


def load_data(run, cfg, device):
    meta = read_mapping(run / "embedding.json")
    for file, key in [("embedding.npy", "sha256"), ("config.json", "config_sha256"),
                      ("input.json", "input_sha256")]:
        if sha256(run / file) != meta[key]:
            raise ValueError(f"hash mismatch: {file}")
    x = torch.from_numpy(np.load(run / "embedding.npy")).to(device)
    seen = np.asarray(read_mapping(run / "input.json")["seen"])
    perm = np.random.default_rng(cfg["seed"]).permutation(seen)
    n = cfg["validation_items"]
    val, fit = np.sort(perm[:n]), np.sort(perm[n:])
    split = dict(train=fit.tolist(), validation=val.tolist())
    path = run / "rq_split.json"
    if path.exists() and read_mapping(path) != split:
        raise ValueError("item split changed")
    if not path.exists():
        save_json(path, split)
    return x, x[fit - 1], x[val - 1], x[seen - 1]


@torch.no_grad()
def evaluate(net, val, seen, cfg, full=None):
    net.eval()
    batch = cfg["eval_batch_size"]
    keys = ["loss", "reconstruction_loss", "codebook_loss", "commitment_loss"]
    sums = torch.zeros(len(keys), dtype=torch.float64, device=val.device)
    for xb in val.split(batch):
        out = net(xb)
        sums += torch.stack([getattr(out, k) for k in keys]) * len(xb)
    metrics = dict(zip(["val_loss", "val_recon", "val_codebook", "val_commitment"],
                       (sums / len(val)).tolist()))

    def stats(x):
        codes = torch.cat([net(xb).codebook_indices for xb in x.split(batch)])
        return catalog_stats(codes.cpu().numpy(), codebook_sizes(cfg["rq"]))

    metrics.update(stats(seen))
    if full is not None:
        metrics["full_catalog"] = stats(full)
    return metrics


def checkpoint(run, state, changed):
    # Rename on the same filesystem. A later last.pt cannot mutate an earlier best.
    tmp = run / "last.tmp"
    torch.save(state, tmp)
    tmp.replace(run / "last.pt")
    for key in changed:
        tmp = run / f"best_{key}.tmp"
        tmp.unlink(missing_ok=True)
        os.link(run / "last.pt", tmp)
        tmp.replace(run / f"best_{key}.pt")


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def audit(run, cfg, data):
    full, _, val, seen = data
    last = load_checkpoint(run / "last.pt")
    report = dict(epochs=last["epoch"], stale=last["stale"], best=last["best"],
                  codebook_sizes=codebook_sizes(cfg["rq"]),
                  checkpoints={})
    for key in MONITORS:
        file = run / f"best_{key}.pt"
        saved = load_checkpoint(file)
        if saved["config"] != cfg or saved["epoch"] != last["best"][key]["epoch"]:
            raise ValueError(f"inconsistent {key} checkpoint")
        model = build(cfg, full.device)
        model.load_state_dict(saved["model"])
        metrics = evaluate(model, val, seen, cfg, full)
        for name, value in saved["metrics"].items():
            if name not in metrics:
                continue
            if not np.allclose(metrics[name], value, rtol=1e-6, atol=1e-8):
                raise ValueError(f"reload mismatch: {key} {name}")
        report["checkpoints"][key] = dict(epoch=saved["epoch"], sha256=sha256(file),
                                          **metrics)
    save_json(run / "report.json", report)
    print("AUDIT OK", report["best"], flush=True)


def train(run, cfg, data, resume):
    _, x, val, seen = data
    net = build(cfg, x.device)
    opt = torch.optim.AdamW(net.parameters(), **cfg["optimizer"])
    epoch, stale, best = 0, 0, {}
    log = run / "history.jsonl"
    if resume:
        saved = load_checkpoint(run / "last.pt")
        if saved["config"] != cfg:
            raise ValueError("configuration changed")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        epoch, stale, best = saved["epoch"], saved["stale"], saved["best"]
        torch.set_rng_state(saved["rng"])
        if x.is_cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        if not log.exists() or len(log.read_text().splitlines()) != epoch:
            raise ValueError("history and checkpoint disagree")
    else:
        if (run / "last.pt").exists() or log.exists():
            raise FileExistsError("use --resume for an existing run")
        with torch.no_grad():
            net.train()
            net.maybe_initialize_codebooks(net.project_to_core(net.encode(x)))
        if not net.codebooks_initialized:
            raise ValueError("failed to initialize on all RQ training items")
    print("Codebooks", [list(table.weight.shape) for table in net.codebooks], flush=True)
    print("RQ train/validation/seen", len(x), len(val), len(seen),
          "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    while stale < cfg["patience"]:
        epoch += 1
        start = time.monotonic()
        net.train()
        total = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), device=x.device).split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            out = net(x[idx])
            out.loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            total += out.loss.detach() * len(idx)
        metrics = evaluate(net, val, seen, cfg)
        metrics["train_loss"] = total.item() / len(x)
        changed, stale = update_bests(best, stale, metrics, epoch)
        state = dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                     config=cfg, best=best, stale=stale, metrics=metrics,
                     rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if x.is_cuda else None)
        checkpoint(run, state, changed)
        row = dict(epoch=epoch, stale=stale, improved=changed,
                   seconds=round(time.monotonic() - start, 4), **metrics)
        with log.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(epoch, "train %.7f val %.7f recon %.7f coll %.4f usage %s stale %d" %
              (metrics["train_loss"], metrics["val_loss"], metrics["val_recon"],
               metrics["collision_rate"], metrics["usage"], stale), changed, flush=True)
    print("EARLY STOP", epoch, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg = read_mapping(args.run / "config.json")
    if version("autoencoders") != cfg["autoencoders"]:
        raise ValueError("wrong autoencoders version")
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    data = load_data(args.run, cfg, args.device)
    if not args.audit_only:
        train(args.run, cfg, data, args.resume)
    audit(args.run, cfg, data)


if __name__ == "__main__":
    main()
