"""Vary only SBERT cloud semantic depth; reuse archived edge and 2+2 outputs."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .beauty_joint import publish, test_views, config, run_stage
from .compare_report import decode, verify
from .compare_run import coverage
from .datasets import read_mapping
from .preprocess import sha256
from .rec_report import compare

DEPTHS = (1, 3)


def prepare(base, out, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha outside [0,1]")
    src = base / "sbert"
    cfg = config(src)
    samples = read_mapping(src/"views.json")
    for name, digest in samples.items():
        assert sha256(src/("rt2.npy" if name == "rt2" else name)) == digest
    assert sha256(src/"sid.npy") == cfg["sid_sha256"]
    weights = {}
    for role, epoch in (("cloud",5),("edge",10)):
        ref = read_mapping(src/f"{role}_results.json")
        assert ref["epoch"] == epoch
        assert sha256(src/role/"best_ndcg5.pt") == ref["sha256"]
        weights[role] = {k:ref[k] for k in ("epoch","sha256")}
    for depth in DEPTHS:
        d = out/f"d{depth}"
        for i in (1,2):
            (d/f"sbert_{i}").mkdir(parents=True,exist_ok=True)
        wire = dict(cfg["transport"], prefix_depth=depth, budget_bytes=15*(depth+1))
        info = dict(base=str(base.resolve()), samples=samples, weights=dict(sbert=weights),
                    transport=dict(sbert=wire), semantic_split=f"{depth}+{4-depth}",
                    fusion=dict(policy="fixed",cloud_alpha=dict(sbert=alpha),
                                edge_alpha=dict(sbert=1-alpha),validation_search=False,trainable=False))
        file=d/"inputs.json"
        if file.exists():
            assert read_mapping(file)==info
        else:
            publish(file,info)


def hits10(rank):
    return (rank>0)&(rank<=10)


def losses(edge, joint, included):
    ref, hit = hits10(edge), hits10(joint)
    lost = ref & ~hit
    assert not (hit & ~included).any()
    return dict(edge_hits10=int(ref.sum()), retained10=int((ref & hit).sum()),
                lost10=int(lost.sum()), missing_prefix10=int((lost & ~included).sum()),
                lost_with_prefix10=int((lost & included).sum()), gained10=int((~ref & hit).sum()))


def audit(out):
    meta=read_mapping(out/"d1/inputs.json")
    src=Path(meta["base"])/"sbert"
    a, views=test_views(src)
    table=np.load(src/"sid.npy").astype(np.int64)
    scores, edges, reference, rows, paired = {}, {}, {}, {}, {}
    old=read_mapping(src/"edge_results.json")
    for i,hist in views.items():
        key = "realtime" if i==1 else "realtime2"
        with np.load(src/f"edge_{key}.npz") as z:
            metric=verify(z,a,hist,old[key],scores,f"edge_{i}")
            edges[i]=z["rank"]
            reference[f"edge_{i}"]={k:metric[k] for k in ("hits10","hr5","hr10","hr20","ndcg5","ndcg10","ndcg20","mrr10")}
    archives = [("d1",1,out/"d1"),("d3",3,out/"d3"),
                ("d2a0",2,src.parents[1]/"joint20_fixed000_s37"),
                ("d2a5",2,src.parents[1]/"joint20_fixed050_s37")]
    inputs={}
    for name,depth,root in archives:
        cfg=read_mapping(root/"inputs.json")
        assert cfg["weights"]["sbert"]==meta["weights"]["sbert"] and cfg["samples"]==meta["samples"]
        alpha=cfg["fusion"]["cloud_alpha"]["sbert"]
        inputs[name]=dict(alpha=alpha,depth=depth,sha256=sha256(root/"inputs.json"))
        prefixes=table[:,:depth] @ (64**np.arange(depth-1,-1,-1))
        possible=np.bincount(prefixes,minlength=64**depth)
        packet=None
        for i,hist in views.items():
            folder=root/f"sbert_{i}"
            key=f"{name}_{i}"
            result=read_mapping(folder/"test.json")
            assert result["alpha"]==alpha and result["config_sha256"]==inputs[name]["sha256"]
            with np.load(folder/"prefix20.npz") as z:
                metric=verify(z,a,hist,result,scores,key)
                p=z["packet"]
                if packet is not None:
                    np.testing.assert_array_equal(p,packet)
                packet=p
                assert result["bytes"]==packet.shape[1]==15*(depth+1)
                assert result["useful_bits"]==8*result["bytes"]
                keys=decode("prefix20",p,depth)
                assert (possible[keys]>0).all()
                ids=z["items"]
                assert ((ids==0)|(prefixes[ids-1,None]==keys[:,None,:]).any(2)).all()
                for k,v in coverage(src,keys,a["y"],"prefix20",depth).items():
                    assert result[k]==v
                included=(prefixes[a["y"]-1,None]==keys).any(1)
                extra=losses(edges[i],z["rank"],included)
                assert extra["retained10"]+extra["gained10"]==metric["hits10"]
            resources=read_mapping(folder/"resources.json")
            if depth==2:
                # Count projections analytically using the same backbone, without model inference.
                resources["cloud_flops"]=read_mapping(out/"d1/cloud_costs.json")["2"]
            rows[key]=dict(**metric,**extra,depth=depth,resources=resources)
            paired[key+"_minus_edge"]=compare(scores[key],scores[f"edge_{i}"])
    for i in (1,2):
        for name in ("d1","d3"):
            paired[f"{name}_{i}_minus_d2a0"]=compare(scores[f"{name}_{i}"],scores[f"d2a0_{i}"])
    publish(out/"report.json",dict(results=rows,edge=reference,paired=paired,
            inputs=inputs,weights=meta["weights"],samples=meta["samples"]))
    print("Verified 4 new runs, archived 2+2, and edge-only ranks",len(a["u"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--stage",choices=["prepare","test","bench","audit"],required=True)
    p.add_argument("--base",type=Path)
    p.add_argument("--qwen",type=Path)
    p.add_argument("--depth",type=int,choices=DEPTHS)
    p.add_argument("--sid-alpha",type=float,default=0.)
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    if a.stage=="prepare":
        prepare(a.base,a.out,a.sid_alpha)
    elif a.stage=="audit":
        audit(a.out)
    else:
        for depth in ([a.depth] if a.depth else DEPTHS):
            folder=a.out/f"d{depth}"
            run_stage(Path(read_mapping(folder/"inputs.json")["base"]),folder,a.stage,"sbert",a.qwen)
