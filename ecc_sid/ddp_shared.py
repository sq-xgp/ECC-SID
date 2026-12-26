"""Optional one-node DDP communication hook for contended, PCIe-only GPUs."""
from datetime import timedelta
import os
import tempfile
import torch
import torch.distributed as dist


class SharedReduction:
    def __init__(self, n):
        self.rank=dist.get_rank()
        self.world=dist.get_world_size()
        self.group=dist.new_group(backend="gloo",timeout=timedelta(hours=3))
        self.n=((n+1023)//1024)*1024
        path=[None]
        if self.rank==0:
            fd,path[0]=tempfile.mkstemp(dir="/dev/shm",prefix="sid-reduce-")
            os.close(fd)
        dist.broadcast_object_list(path,src=0,group=self.group)
        self.buf=torch.from_file(path[0],shared=True,size=(self.world+1)*self.n,
                                 dtype=torch.float32).view(self.world+1,self.n)
        dist.barrier(group=self.group)
        if self.rank==0:
            os.unlink(path[0])
        self.local=self.buf[self.rank]
        self.result=self.buf[-1]
        self.local.zero_()
        per=self.n//self.world
        self.result[per*self.rank:per*(1+self.rank)].zero_()
        dist.barrier(group=self.group)
        for t in (self.local,self.result):
            rc=torch.cuda.cudart().cudaHostRegister(t.data_ptr(),t.numel()*4,0)
            if int(rc)!=0:
                raise RuntimeError(f"cannot pin communication workspace: {rc}")

    def reduce(self,x):
        n=x.numel()
        assert x.dtype==torch.float32 and n<=self.n and x.is_contiguous()
        self.local[:n].copy_(x)
        # Before anyone writes output, all readers of the previous output have finished.
        dist.barrier(group=self.group)
        q=(n+self.world-1)//self.world
        lo,hi=q*self.rank,min(n,q*(self.rank+1))
        if hi>lo:
            result=self.result[lo:hi]
            torch.sum(self.buf[:self.world,lo:hi],dim=0,out=result)
            result.div_(self.world)
        dist.barrier(group=self.group)
        x.copy_(self.result[:n])
        return x

    def close(self):
        for t in (self.local,self.result):
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())


def allreduce(state,bucket):
    fut=torch.futures.Future()
    fut.set_result(state.reduce(bucket.buffer()))
    return fut
