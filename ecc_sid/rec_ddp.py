"""Single-node DDP continuation. Global batch construction belongs to the original trainer."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .datasets import read_mapping
from .rec_eval import data, evaluate, load_model, precision
from .rec_train import batches, optimizer, save
from .preprocess import save_json


def publish(path, obj):
    tmp = path.with_suffix(".partial")
    save_json(tmp, obj)
    tmp.replace(path)


def span(n, rank, world):
    size, rest = divmod(n, world)
    lo = rank*size + min(rank, rest)
    return lo, lo + size + int(rank < rest)


class LocalSum(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h, y):
        if h.shape[0] == 0:
            # Join all DDP buckets with zero derivatives. Do not forward a dummy example.
            return sum(p.reshape(-1)[0]*0 for p in self.net.parameters())
        return self.net(h, y)[0].sum()


def setup(world):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        if world != 8 or int(os.environ["WORLD_SIZE"]) != world:
            raise RuntimeError("expected exactly eight local workers")
        dist.init_process_group("nccl", timeout=timedelta(hours=3),
                                device_id=torch.device("cuda", rank))
    return rank


def wrap(net, world):
    if world == 1:
        return net
    shared = os.environ.get("SID_REDUCTION") == "shared"
    worker = DistributedDataParallel(LocalSum(net), device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=2048 if shared else 64)
    if shared:
        from .ddp_shared import SharedReduction, allreduce
        worker.reduction = SharedReduction(sum(p.numel() for p in net.parameters()))
        worker.register_comm_hook(worker.reduction,allreduce)
    return worker


def update(worker, net, opt, cfg, train, ids, width, step, rank, world):
    h, y, _ = train
    n = len(ids)
    lo, hi = span(n, rank, world)
    local = ids[lo:hi]
    for g in opt.param_groups:
        g["lr"] = g["peak"] * min(1., step/cfg["warmup"])
    opt.zero_grad(set_to_none=True)
    with precision(net):
        if world == 1:
            loss = net(h[local, -width:], y[local])[0].mean()
        else:
            # DDP averages gradients over world ranks. Each of 5 digits has equal weight.
            s = worker(h[local, -width:], y[local])
            loss = s * (world / (n*len(cfg["sizes"])))
    loss.backward()
    mean = loss.detach().clone()
    if world > 1:
        dist.all_reduce(mean)
        mean.div_(world)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"], error_if_nonfinite=True)
    opt.step()
    return mean, norm


def epoch_plan(train, cfg, epoch):
    lengths = train[0].ne(0).sum(1).cpu().numpy()
    plan = batches(lengths, cfg["batch"], cfg["seed"] + epoch)
    order = np.concatenate([ids for ids, _ in plan])
    assert len(order) == len(lengths) and (np.bincount(order, minlength=len(lengths)) == 1).all()
    return plan, torch.as_tensor(order, device="cuda")


def restore(path, net, opt, cfg, rank):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert saved["config"] == cfg and saved["kind"] == "cloud" and "val" in saved
    assert saved["stale"] < cfg["patience"] and not saved["scaler"]
    net.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    if "rank_rng" in saved:
        cpu, gpu = saved["rank_rng"][rank]
    else:
        cpu, gpu = saved["cpu_rng"], saved["gpu_rng"]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    assert torch.equal(torch.get_rng_state(), cpu) and torch.equal(torch.cuda.get_rng_state(), gpu)
    assert len(opt.state) == len(saved["optimizer"]["state"])
    for group, old in zip(opt.param_groups, saved["optimizer"]["param_groups"], strict=True):
        assert group["lr"] == old["lr"] and group["peak"] == old["peak"]
        assert opt.state[group["params"][0]]["step"].item() == saved["step"]
    return {k: saved[k] for k in ("epoch", "step", "stale", "best")}


def train(run, qwen, control):
    world = 8
    rank = setup(world)
    cfg = read_mapping(run / "config.json")
    assert cfg["batch"] == 64 and cfg["cloud"]["precision"] == "bf16"
    assert cfg["representation"] == "sid" and cfg["dataset"] == "mind_small"
    out = run/"cloud"
    if (out/"done.json").exists():
        raise RuntimeError("finished")
    torch.manual_seed(cfg["seed"])
    _, net = load_model(run, "cloud", qwen, init=False)
    train_data = data(run, "train")
    val = data(run, "validation") if rank == 0 else None
    opt = optimizer(net, cfg)
    worker = wrap(net, world)
    # Idle peers wait on CPU while rank 0 validates. No spinning CUDA collectives.
    control_group = worker.reduction.group if hasattr(worker,"reduction") else dist.new_group(
        backend="gloo", timeout=timedelta(hours=3))
    state = restore(out/"last.pt", net, opt, cfg, rank)
    epoch, step, stale, best = [state[k] for k in ("epoch","step","stale","best")]
    assert step == epoch * math.ceil(len(train_data[0])/cfg["batch"])
    dist.barrier()
    if rank == 0:
        publish(control/"ready.json", dict(**state, world=world, pid=os.getpid()))
    # Never start the next epoch until the supervisor has completed the handoff.
    until = time.monotonic()+300
    while not (control/"go.json").is_file():
        if time.monotonic() > until:
            raise TimeoutError("no commit from supervisor")
        time.sleep(.2)
    assert read_mapping(control/"go.json")["epoch"] == epoch
    while stale < cfg["patience"]:
        epoch += 1
        started = time.monotonic()
        worker.train()
        plan, order = epoch_plan(train_data, cfg, epoch)
        total = torch.zeros((), device="cuda")
        dist.barrier()
        start = time.monotonic()
        for j, (idx, width) in enumerate(plan, 1):
            b = (j-1)*cfg["batch"]
            step += 1
            loss, norm = update(worker, net, opt, cfg, train_data, order[b:b+len(idx)],
                                width, step, rank, world)
            total += loss * len(idx)
            if rank == 0 and (j in (1, 50, len(plan)) or j%250 == 0):
                count = b+len(idx)
                avg = total.item()/count
                elapsed = time.monotonic()-start
                print(epoch,j,len(plan),"mean loss",round(avg,6),"grad",round(norm.item(),4),
                      "seconds",round(elapsed,2),"peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),
                      "DDP8",flush=True)
                publish(control/"progress.json",dict(epoch=epoch,step=step,batch=j,batches=len(plan),
                        samples=count,loss=avg,seconds=elapsed,samples_s=count/elapsed))
        states = [None]*world
        dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state()))
        if rank == 0:
            record = dict(epoch=epoch,step=step,config=cfg,kind="cloud",
                    train_loss=total.item()/len(train_data[0]),best=best,stale=stale,
                    cpu_rng=states[0][0],gpu_rng=states[0][1],rank_rng=states,
                    model=net.state_dict(),optimizer=opt.state_dict(),scaler={})
            save(out/"pre_validation.pt",record)
            torch.cuda.empty_cache()
            metrics = evaluate(net,cfg,val,run)
            changed = []
            for key, sign in (("loss",-1), ("ndcg5",1)):
                value = metrics[key]
                if not math.isfinite(value):
                    raise ValueError(key)
                if key not in best or sign*value > sign*best[key]["value"]:
                    best[key] = dict(value=value,epoch=epoch)
                    changed.append(key)
            stale = 0 if changed else stale+1
            record.update(stale=stale,val=metrics)
            save(out/"last.pt",record,changed)
            row = dict(epoch=epoch,step=step,train_loss=record["train_loss"],val=metrics,best=best,
                       improved=changed,stale=stale,seconds=time.monotonic()-started)
            publish(out/f"epoch_{epoch:04d}.json",row)
            print("VALIDATED",json.dumps(row),flush=True)
            if stale >= cfg["patience"]:
                publish(out/"done.json",dict(epoch=epoch,step=step,stale=stale,best=best))
                print("EARLY STOP",epoch,best,flush=True)
        votes = [stale]
        dist.broadcast_object_list(votes,src=0,group=control_group)
        stale = votes[0]
    if hasattr(worker,"reduction"):
        worker.reduction.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--qwen",type=Path,required=True)
    p.add_argument("--control",type=Path,required=True)
    args=p.parse_args()
    train(args.run,args.qwen,args.control)
