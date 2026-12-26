"""Fixed-count Beauty protocol on frozen Leave-3 checkpoints. No training."""
import argparse
from pathlib import Path
import os
import numpy as np
import torch

from .compare_run import evaluate_wire, restore, coverage
from .compare_report import decode, verify
from .compare_cost import timing, flops, resources
from .compare_wire import receive, send
from .rec_report import compare
from .rec_eval import precision
from .datasets import read_mapping
from .preprocess import save_json, sha256

MODES = {"sbert": "prefix20", "item": "scored20"}



def publish(file, obj):
    temp = file.with_suffix(".tmp")
    save_json(temp, obj)
    temp.replace(file)


def config(src):
    cfg = read_mapping(src / "config.json")
    assert cfg["history"] == cfg["beam"] == cfg["topk"] == 20
    assert cfg["cloud"]["precision"] == "bf16" and cfg["edge"]["precision"] == "fp32"
    if src.name == "sbert":
        assert cfg["sizes"] == [64]*4 + [22] and cfg["rq_epoch"] == 323
    cfg["transport"] = dict(prefix_count=20, item_scored=20, score_bits=6, log_gap=12.,
                            budget_bytes=45 if src.name == "sbert" else 50)
    return cfg


def prepare(base, out, alpha):
    if not all(0 <= x <= 1 for x in alpha.values()):
        raise ValueError("invalid cloud weight")
    meta = read_mapping(base / "item/views.json")
    weights = {}
    for v in MODES:
        src = base / v
        assert read_mapping(src / "views.json") == meta
        for key, val in meta.items():
            assert sha256(src / ("rt2.npy" if key == "rt2" else key)) == val
        weights[v] = {}
        for role in ("cloud", "edge"):
            ref = read_mapping(src / f"{role}_results.json")
            assert sha256(src / role / "best_ndcg5.pt") == ref["sha256"]
            weights[v][role] = {k: ref[k] for k in ("epoch", "sha256")}
        assert [weights[v][s]["epoch"] for s in ("cloud", "edge")] == (
            [5, 10] if v == "sbert" else [7, 7])
        for r in (1, 2):
            (out / f"{v}_{r}").mkdir(exist_ok=True)
    info = dict(fusion=dict(policy="fixed", cloud_alpha=alpha,
                            edge_alpha={k: 1-v for k, v in alpha.items()},
                            validation_search=False, trainable=False),
                base=str(base.resolve()), weights=weights, samples=meta,
                transport={v: config(base/v)["transport"] for v in MODES})
    file = out / "inputs.json"
    if file.exists():
        assert read_mapping(file) == info
    else:
        publish(file, info)


def test_views(src):
    a = dict(np.load(src / "test.npz"))
    val = dict(np.load(src / "validation.npz"))
    two = np.load(src / "rt2.npy")
    assert len(np.unique(a["u"])) == len(two) == 22363
    for key in ("h", "u"):
        np.testing.assert_array_equal(val[key], a[key])
    np.testing.assert_array_equal(a["rt"], np.column_stack((a["h"][:, 1:], val["y"])))
    np.testing.assert_array_equal(two[:, :-1], a["rt"][:, 1:])
    assert not (a["rt"] == two[:, -1:]).any()
    assert not (two == a["y"][:, None]).any()
    return a, {1: a["rt"], 2: two}


def device(xs):
    return tuple(torch.as_tensor(x, device="cuda", dtype=torch.long) for x in xs)


@torch.inference_mode()
def run_stage(base, out, stage, variant, qwen):
    src = base / variant
    mode, cfg = MODES[variant], config(src)
    cloud, edge = (restore(src, qwen, k) for k in ("cloud", "edge"))
    info = read_mapping(out / "inputs.json")
    alpha = info["fusion"]["cloud_alpha"][variant]
    cfg["transport"] = info["transport"][variant]
    a, views = test_views(src)
    if stage == "test":
        packet = None
        for i, hist in views.items():
            d = out / f"{variant}_{i}"
            data = device((a["h"], hist, a["y"], a["u"]))
            rows, packet = evaluate_wire(src, cloud, edge, cfg, data, mode, [alpha],
                                         "test", pkt=packet, dest=d)
            publish(d / "test.json", dict(**rows[0], config_sha256=sha256(out / "inputs.json")))
        return
    idx = np.random.default_rng(cfg["seed"]).permutation(len(a["u"]))[:200]
    h, = device([a["h"][idx]])
    t = cfg["transport"]
    if "prefix_depth" in t:
        publish(out/"cloud_costs.json", {str(d):flops(cloud,cfg,mode,d) for d in (1,2,3)})
    with precision(cloud):
        down = timing(lambda i: send(cloud, h[i:i+1], mode, t))
    for i, hist in views.items():
        d = out / f"{variant}_{i}"
        rt, = device([hist[idx]])
        packet = torch.as_tensor(np.load(d / f"{mode}.npz")["packet"][idx], device="cuda")
        with precision(edge):
            cost = timing(lambda j: receive(edge, rt[j:j+1], packet[j:j+1], mode, alpha, cfg))
        publish(d / "resources.json", dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                device=torch.cuda.get_device_name(), batch=1, edge=resources(edge),
                cloud=resources(cloud), edge_flops=flops(edge, cfg, mode),
                cloud_flops=flops(cloud, cfg, mode, t.get("prefix_depth", 2)),
                edge_time=cost, cloud_time=down))


def audit(base, out):
    a, views = test_views(base / "item")
    scores, rows, pairs = {}, {}, {}
    for variant, mode in MODES.items():
        src = base / variant
        first = None
        for i, hist in views.items():
            name = f"{variant}_{i}"
            d = out / name
            result = read_mapping(d / "test.json")
            assert result["alpha"] == read_mapping(out/"inputs.json")["fusion"]["cloud_alpha"][variant]
            assert result["config_sha256"] == sha256(out/"inputs.json")
            with np.load(d / f"{mode}.npz") as z:
                metric = verify(z, a, hist, result, scores, name)
                p = z["packet"]
                keys = decode(mode, p)
                if first is not None:
                    np.testing.assert_array_equal(p, first)
                first = p
                ids = z["items"]
                got = ids - 1
                if variant == "sbert":
                    table = np.load(src / "sid.npy").astype(np.int64)
                    got = (table[:, 0]*64 + table[:, 1])[got]
                assert ((ids == 0) | (got[:, :, None] == keys[:, None]).any(2)).all()
                for k, v in coverage(src, keys, a["y"], mode).items():
                    assert result[k] == v
                assert metric["bytes"] == p.shape[1] and metric["useful_bits"] == p.shape[1]*8
            rows[name] = dict(**metric, resources=read_mapping(d / "resources.json"))
        pairs[variant+"_rt2_minus_rt1"] = compare(scores[variant+"_2"], scores[variant+"_1"])
    for i in (1, 2):
        pairs[f"sid_minus_item_rt{i}"] = compare(scores[f"sbert_{i}"], scores[f"item_{i}"])
    publish(out / "report.json", dict(results=rows, paired=pairs, inputs=read_mapping(out/"inputs.json")))
    print("verified all four groups", len(a["y"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--stage", choices=["prepare", "test", "bench", "audit"], required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--qwen", type=Path)
    p.add_argument("--variant", choices=list(MODES))
    p.add_argument("--sid-alpha", type=float, default=0.5)
    p.add_argument("--item-alpha", type=float, default=0.5)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == "prepare":
        prepare(args.base, args.out, dict(sbert=args.sid_alpha, item=args.item_alpha))
    else:
        base = Path(read_mapping(args.out / "inputs.json")["base"])
        if args.stage == "audit":
            audit(base, args.out)
        else:
            for v in ([args.variant] if args.variant else list(MODES)):
                run_stage(base, args.out, args.stage, v, args.qwen)
