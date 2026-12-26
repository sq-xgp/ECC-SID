"""Isolated numerical and timing test. Never writes to the source run."""
from pathlib import Path
import argparse
import os
import time
import numpy as np
import torch
import torch.distributed as dist

from .rec_ddp import setup, wrap, epoch_plan, update, publish, span
from .rec_train import optimizer
from .datasets import read_mapping
from .rec_eval import load_model, data, precision


def errors(a,b):
    total = delta = peak = 0.
    for x,y in zip(a,b,strict=True):
        d = (x-y).float()
        peak=max(peak,d.abs().max().item())
        total+=x.float().norm().item()**2
        delta+=d.norm().item()**2
    return dict(max_abs=peak, rel_l2=(delta/max(1e-30,total))**.5)


def serial_reference(net,opt,cfg,train,ids,width):
    # Independent single-device calculation in the same microbatch shapes as DDP.
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((),device="cuda")
    n=len(ids)
    for g in opt.param_groups:
        g["lr"]=g["peak"]/cfg["warmup"]
    for subset in torch.tensor_split(ids,8):
        if len(subset)==0:
            continue
        with precision(net):
            loss=net(train[0][subset,-width:],train[1][subset])[0].sum() / (n*5)
        loss.backward()
        total += loss.detach()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
    opt.step()
    return total,norm


def probe(src,qwen,d,world,serial=False,check_only=False):
    rank=setup(world)
    if world>1:
        torch.cuda.set_per_process_memory_fraction(17*2**30/torch.cuda.get_device_properties(rank).total_memory)
    cfg=read_mapping(src/"config.json")
    torch.manual_seed(cfg["seed"])
    _,net=load_model(src,"cloud",qwen)
    net.train()
    train=data(src,"train")
    plan,order=epoch_plan(train,cfg,1)
    worker=wrap(net,world)
    result={}
    init=[p.detach().cpu() for p in net.parameters()]
    for name,j in [("tail",len(plan)-1),("full",0)]:
        opt=optimizer(net,cfg)
        idx,width=plan[j]
        n=len(idx)
        ids=order[j*64:j*64+n]
        a,b=span(n,rank,world)
        if world>1:
            shards=[None]*world
            dist.all_gather_object(shards,ids[a:b].cpu().tolist())
            assert sum(shards,[])==ids.cpu().tolist()
        if serial:
            assert world==1
            loss,norm=serial_reference(net,opt,cfg,train,ids,width)
        else:
            loss,norm=update(worker,net,opt,cfg,train,ids,width,1,rank,world)
        if rank==0:
            obj=dict(loss=loss.item(),norm=norm.item(),width=width,n=n,
                     gradients=[p.grad.detach().cpu() for p in net.parameters()],
                     updates=[p.detach().cpu()-x for p,x in zip(net.parameters(),init)])
            path=d/f"ref_{name}.pt"
            if world==1:
                torch.save(obj,path)
                result[name]={k:obj[k] for k in ("n","width","loss","norm")}
            else:
                ref=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
                assert ref["width"]==width and ref["n"]==n
                result[name]=dict(n=n,width=width,loss=obj["loss"],norm=obj["norm"],
                    loss_abs=abs(ref["loss"]-obj["loss"]),norm_abs=abs(ref["norm"]-obj["norm"]),
                    gradients=errors(ref["gradients"],obj["gradients"]),
                    updates=errors(ref["updates"],obj["updates"]))
                del ref
            del obj
            print(name,result[name],flush=True)
        if world>1:
            dist.barrier()
        if name=="tail":
            opt.zero_grad(set_to_none=True)
            del opt
            with torch.no_grad():
                for p,x in zip(net.parameters(),init):
                    p.copy_(x)
    del init
    if serial or check_only:
        if rank==0:
            publish(d/("serial.json" if serial else "matched.json"),result)
        if world>1:
            dist.destroy_process_group()
        return
    for j in range(1,29):
        if j==5:
            torch.cuda.synchronize()
            if world>1:
                dist.barrier()
            start=time.monotonic()
        _,width=plan[j]
        update(worker,net,opt,cfg,train,order[j*64:j*64+64],width,j+1,rank,world)
    torch.cuda.synchronize()
    if world>1:
        dist.barrier()
    elapsed=time.monotonic()-start
    if rank==0:
        result.update(samples_s=24*64/elapsed,seconds=elapsed,steps=24,world=world,
                      peak_gib=torch.cuda.max_memory_reserved()/2**30)
        publish(d/f"probe{world}.json",result)
        print(result,flush=True)
    if world>1:
        dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("qwen",type=Path)
    p.add_argument("dir",type=Path)
    p.add_argument("--serial",action="store_true")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    probe(a.src,a.qwen,a.dir,int(os.environ.get("WORLD_SIZE",1)),a.serial,a.check_only)
