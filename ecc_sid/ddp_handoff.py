"""One-shot safe switchover for a running MIND cloud SID trainer, with single GPU recovery."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
import traceback

from .datasets import read_mapping
from .ddp_boundary import epochs, freeze_boundary, identity, verify, fork_run
from .preprocess import save_json, sha256


def publish(path, x):
    tmp = path.with_suffix(".partial")
    save_json(tmp, x)
    tmp.replace(path)


def free():
    return list(map(int,sp.check_output(["nvidia-smi","--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"],text=True).split()))


def viable():
    # Rank 0 has additional validation workspace. Item ID on GPU 0 retains its own reserve.
    mem = free()
    return len(mem)==8 and all(m >= (55 if i==2 else 39 if i==0 else 35)*1024
                               for i,m in enumerate(mem) if i!=1)


def stop_group(child):
    if child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:
            child.wait(timeout=45)
        except sp.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL)
            child.wait()


def single(dst,qwen,log,mode):
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="1")
    folder=dst/"cloud"
    cmd=[sys.executable,"-u","-m","ecc_sid.rec_"+mode,str(dst),"--kind","cloud","--qwen",str(qwen)]
    if mode == "train":
        if (folder/"done.json").exists():
            return
        # A complete pre-validation snapshot preserves the entire newly trained epoch.
        last=read_mapping(max(folder.glob("epoch_*.json")))
        if last["stale"]>=read_mapping(dst/"config.json")["patience"]:
            publish(folder/"done.json",{k:last[k] for k in ("epoch","step","stale","best")})
            return
        ckpt="last.pt"
        if ((folder/"pre_validation.pt").stat().st_mtime_ns > (folder/"last.pt").stat().st_mtime_ns
                or (folder/"last.pt").stat().st_mtime_ns > max(folder.glob("epoch_*.json")).stat().st_mtime_ns):
            ckpt="pre_validation.pt"
        cmd += ["--resume",ckpt]
    need=(60 if mode=="train" else 40)+15
    while free()[1]<need*1024:
        time.sleep(15)
    env["ECC_SID_PEAK_MIB"]=str((need-15)*1024)
    with log.open("ab") as f:
        sp.run(cmd,check=True,env=env,stdout=f,stderr=sp.STDOUT)


def main(src, work, qwen, pid, start):
    lock=(work/".handoff").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=read_mapping(src/"config.json")
    assert cfg["dataset"]=="mind_small" and cfg["representation"]=="sid"
    assert cfg["only_kind"]=="cloud" and cfg["batch"]==64
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="2,3,4,5,6,7,0,1"
    if (src/"cloud/done.json").exists() or (work/"go.json").exists():
        return
    info=read_mapping(work/"passed.json")
    for x in ("full","tail"):
        assert info[x]["loss_abs"]<1e-4
        assert info[x]["gradients"]["rel_l2"]<1e-4
        assert info[x]["updates"]["rel_l2"]<.005
    assert identity(pid,start,src)
    common=dict(pid=pid,source=str(src),checked=info)
    def mark(stage,**kw):
        publish(work/"status.json",{**common,"stage":stage,"updated":time.time(),**kw})
        print(stage,kw,flush=True)
    assert info["reduction"]==os.environ.get("SID_REDUCTION","nccl")
    mark("waiting")
    for path in epochs(src,pid,start):
        row=read_mapping(path)
        if row["stale"]>=cfg["patience"] or (src/"cloud/done.json").exists():
            mark("stopped")
            return
        if not freeze_boundary(path,pid,start,src,cfg["patience"]):
            mark("deferred",missed=row["epoch"])
            continue
        retired=False
        child=None
        locks=[]
        try:
            if not viable():
                mark("deferred",missed=row["epoch"])
                continue
            epoch=row["epoch"]
            dst=work/f"from_epoch_{epoch}"
            control=dst/"control"
            mark("verifying",epoch=epoch)
            digest=verify(src,row)
            fork_run(src,dst)
            control.mkdir()
            assert sha256(dst/"cloud/last.pt")==digest
            assert read_mapping(dst/"config.json")==cfg
            assert not (dst/"cloud/done.json").exists()
            common.update(epoch=epoch,digest=digest,target=str(dst),step=row["step"])
            publish(control/"boundary.json",common)
            for gpu in range(2,8):
                fd=(Path.home()/".cache/ecc-sid/gpu"/str(gpu)).open("a")
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                locks.append(fd)
            if not viable():
                mark("deferred",missed=epoch)
                continue
            def retire():
                nonlocal retired
                assert identity(pid,start,src)
                assert Path(f"/proc/{pid}/stat").read_text().split()[2]=="T"
                assert not (src/"cloud/done.json").exists()
                assert read_mapping(path)==row
                os.kill(pid,signal.SIGTERM)
                os.kill(pid,signal.SIGCONT)
                for _ in range(300):
                    if not identity(pid,start,src):
                        retired=True
                        return
                    time.sleep(.1)
                raise RuntimeError("single worker has not exited")
            mark("starting")
            # When possible keep the original worker at the boundary until all ranks are ready.
            if free()[1]<30*1024:
                retire()
                for _ in range(300):
                    if free()[1]>=35*1024:
                        break
                    time.sleep(.5)
                else:
                    raise RuntimeError("GPU1 does not have enough memory")
            cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone",
                 "--nproc-per-node=8","--max-restarts=0","-m","ecc_sid.rec_ddp",str(dst),
                 "--control",str(control),"--qwen",str(qwen)]
            log=dst/"cloud.rec_train.log"
            with log.open("ab") as f:
                child=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            deadline=time.monotonic()+420
            while not (control/"ready.json").exists():
                if child.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError("DDP startup failed")
                time.sleep(.5)
            ready=read_mapping(control/"ready.json")
            assert all(row[k]==ready[k] for k in ("epoch","step","stale","best"))
            if not retired:
                retire()
            assert not identity(pid,start,src)
            cloud=(src/".cloud_lock").open("a")
            locks.append(cloud)
            old_gpu=(Path.home()/".cache/ecc-sid/gpu/1").open("a")
            locks.append(old_gpu)
            for token in (cloud,old_gpu):
                for _ in range(150):
                    try:
                        fcntl.flock(token,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(.1)
                else:
                    raise TimeoutError("original launcher's lock did not release")
            assert child.poll() is None
            publish(work/"go.json",common)
            publish(control/"go.json",dict(epoch=epoch))
            mark("ddp")
            rc=child.wait()
            if rc!=0 or not (dst/"cloud/done.json").exists():
                raise RuntimeError(f"DDP exit {rc}")
        except Exception as exc:
            traceback.print_exc()
            if child is not None:
                stop_group(child)
            if not retired:
                mark("deferred",reason=str(exc))
                continue
            mark("fallback",reason=str(exc))
            single(dst,qwen,dst/"cloud.rec_train.log","train")
        finally:
            if not retired and identity(pid,start,src):
                os.kill(pid,signal.SIGCONT)
            for fd in locks:
                fd.close()
        mark("testing")
        if not (dst/"cloud_results.json").exists():
            single(dst,qwen,dst/"cloud.rec_eval.log","eval")
        mark("complete")
        return
    mark("stopped")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("qwen",type=Path)
    p.add_argument("pid",type=int)
    p.add_argument("start",type=int)
    a=p.parse_args()
    main(a.src.resolve(),a.work.resolve(),a.qwen.resolve(),a.pid,a.start)
