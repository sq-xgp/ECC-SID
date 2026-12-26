"""Guard the live, unmodified trainer's complete epoch boundary (Linux)."""
import ctypes
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import struct
import time

from .datasets import read_mapping
from .preprocess import sha256


def identity(pid, start, src):
    proc = Path("/proc") / str(pid)
    try:
        cmd = (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
        stat = (proc / "stat").read_text().split()
        return (proc.stat().st_uid == os.getuid() and stat[21] == str(start)
                and cmd[1:5] == ["-u", "-m", "ecc_sid.rec_train", str(src)]
                and cmd[-2:] == ["--kind", "cloud"])
    except (OSError, IndexError):
        return False


def last_line(log):
    with log.open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 16384))
        return f.read().splitlines()[-1].decode()


def epochs(src, pid, start):
    # Watch the JSON close following the final optimizer/validation/best-checkpoint saves.
    # This watch reports only future writes, never a stale epoch from the directory.
    lib = ctypes.CDLL(None, use_errno=True)
    fd = lib.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno())
    folder = src/"cloud"
    try:
        if lib.inotify_add_watch(fd, os.fsencode(folder), 8) < 0:
            raise OSError(ctypes.get_errno())
        while identity(pid, start, src) and not (folder/"done.json").exists():
            if not select.select([fd], [], [], 15)[0]:
                continue
            events = os.read(fd,65536)
            offset = 0
            while offset < len(events):
                _, mask, _, size = struct.unpack_from("iIII", events, offset)
                name = events[offset+16:offset+16+size].split(b"\0")[0].decode()
                offset += 16 + size
                if mask & 8 and re.fullmatch(r"epoch_[0-9]{4,}\.json", name):
                    yield folder/name
    finally:
        os.close(fd)


def freeze_boundary(path, pid, start, src, patience):
    # The original next epoch starts by sorting and bucketing 1.75M rows on CPU.
    # Fail closed if the event arrived late, if a new batch ran or if stopping is due.
    row = read_mapping(path)
    folder = path.parent
    log = src/"cloud.rec_train.log"
    if row["stale"] >= patience or (folder/"done.json").exists():
        return False
    deadline = path.stat().st_mtime_ns + 30_000_000
    line = "VALIDATED " + json.dumps(row)
    while time.time_ns() < deadline:
        if last_line(log) == line:
            break
        time.sleep(.0003)
    else:
        return False
    if not identity(pid,start,src) or time.time_ns() >= deadline:
        return False
    os.kill(pid,signal.SIGSTOP)
    accepted = False
    try:
        while time.time_ns() < deadline:
            if Path(f"/proc/{pid}/stat").read_text().split()[2] == "T":
                accepted = (last_line(log) == line and identity(pid,start,src)
                            and not (folder/"done.json").exists())
                return accepted
            time.sleep(.0003)
        return False
    finally:
        if not accepted and identity(pid,start,src):
            os.kill(pid,signal.SIGCONT)


def verify(src, row):
    import torch
    cfg = read_mapping(src/"config.json")
    folder = src/"cloud"
    assert not (folder/"done.json").exists()
    def load(name):
        return torch.load(folder/name, map_location="cpu", weights_only=True, mmap=True)
    state = load("last.pt")
    pre = load("pre_validation.pt")
    assert state["config"] == pre["config"] == cfg and state["kind"] == "cloud"
    assert row["stale"] < cfg["patience"]
    assert state["step"] == row["epoch"] * math.ceil(1755078/cfg["batch"])
    for k in ("epoch","step","train_loss","val","best","stale"):
        assert state[k] == row[k], k
    assert state["step"] == pre["step"] and state["epoch"] == pre["epoch"]
    assert not state["scaler"]
    for k in ("cpu_rng","gpu_rng"):
        assert torch.equal(state[k],pre[k]) and state[k].numel() > 0
    for key, val in state["model"].items():
        assert torch.equal(val,pre["model"][key]) and torch.isfinite(val).all(), key
    opt = state["optimizer"]
    assert opt["param_groups"] == pre["optimizer"]["param_groups"]
    assert sum(len(g["params"]) for g in opt["param_groups"]) == len(opt["state"]) > 0
    for g in opt["param_groups"]:
        assert g["lr"] == g["peak"] * min(1.,row["step"]/cfg["warmup"])
    for key, value in opt["state"].items():
        assert value["step"].item() == row["step"]
        for k in ("exp_avg","exp_avg_sq"):
            assert torch.equal(value[k],pre["optimizer"]["state"][key][k])
            assert torch.isfinite(value[k]).all()
    best,stale={},0
    for epoch in range(1,row["epoch"]+1):
        item = read_mapping(folder/f"epoch_{epoch:04d}.json")
        improved=[]
        for key,sign in (("loss",-1),("ndcg5",1)):
            x=item["val"][key]
            assert math.isfinite(x)
            if key not in best or sign*x > sign*best[key]["value"]:
                best[key]=dict(epoch=epoch,value=x)
                improved.append(key)
        stale=0 if improved else stale+1
        assert (best,stale,improved)==(item["best"],item["stale"],item["improved"])
    for key in best:
        assert load(f"best_{key}.pt")["epoch"] == best[key]["epoch"]
    return sha256(folder/"last.pt")


def fork_run(src,dst):
    # All future writes go through a separate directory and atomic checkpoint replacement.
    dst.mkdir()
    for name in ("config.json","train.npz","validation.npz","test.npz","sid.json",
                 "sid.npy","multiplicity.npy","original_ids.json"):
        if (src/name).exists():
            (dst/name).symlink_to(src/name)
    folder=dst/"cloud"
    folder.mkdir()
    for p in (src/"cloud").iterdir():
        if p.suffix in (".pt",".json"):
            os.link(p, folder/p.name)
