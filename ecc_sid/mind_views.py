"""Additional MIND experiments using immutable leave-six samples and edge weights."""
import argparse
from pathlib import Path
import numpy as np

from .datasets import ROOT, read_mapping
from .preprocess import save_json, sha256


def view(h, full, validation, count):
    if not 0 <= count <= 5 or h.shape != full.shape or h.shape[1] < 5:
        raise ValueError("invalid MIND view")
    live = full[:, -5:]
    np.testing.assert_array_equal(live[:, 0], validation)
    np.testing.assert_array_equal(full[:, :-5], h[:, 5:])
    if (live <= 0).any():
        raise ValueError("missing live event")
    return np.concatenate((h[:, count:], live[:, :count]), axis=1)


def share_sid(old, new, cfg):
    """A new counterpart inherits the original vocabulary, even when some rows are unused."""
    import shutil
    meta = read_mapping(old / "sid.json")
    table = np.load(old / "sid.npy")
    if (cfg["sizes"] != read_mapping(old / "config.json")["sizes"] or
            table.shape != (cfg["items"], 5) or table.min() < 0 or
            (table >= cfg["sizes"]).any() or len(np.unique(table, axis=0)) != len(table) or
            sha256(old / "sid.npy") != cfg["sid_sha256"] or meta["sha256"] != cfg["sid_sha256"]):
        raise ValueError("inconsistent frozen vocabulary")
    for name in ("sid.npy", "multiplicity.npy", "sid.json", "original_ids.json"):
        if name == "original_ids.json" and "k5" not in cfg:
            continue
        shutil.copyfile(old / name, new / name)
        assert sha256(old / name) == sha256(new / name)


def prepare(source, out, qwen):
    src = source.resolve()
    d = src / "samples"
    meta = read_mapping(d / "manifest.json")
    base = read_mapping(ROOT / "configs/recommend/beauty_compare.json")
    if sha256(qwen / "model.safetensors") != base["qwen_sha256"]:
        raise ValueError("Qwen weights changed")
    files = ["train.npz", "validation.npz", "test.npz"]
    for name in files + ["items.json"]:
        if sha256(d / name) != meta["output_sha256"][name]:
            raise ValueError(name)
    items = read_mapping(d / "items.json")
    with np.load(d / "test.npz") as t, np.load(d / "validation.npz") as v:
        for name in ("h", "u"):
            np.testing.assert_array_equal(t[name], v[name])
        assert len(np.unique(t["u"])) == len(t["y"]) == meta["users"]
        assert t["h"].shape == (meta["users"], 50)
        np.testing.assert_array_equal(view(t["h"], t["rt"], v["y"], 5), t["rt"])
    out.mkdir(parents=True, exist_ok=False)
    info = dict(source=str(src), samples=meta["output_sha256"], edge={})
    for variant in ("item", "sid"):
        old = src / variant
        c = read_mapping(old / "config.json")
        if (c["dataset"], c["realtime"], c["history"], c["only_kind"], c["items"]) != (
                "mind_small", 5, 50, "edge", len(items)):
            raise ValueError("unexpected frozen run")
        for key in ("seed", "batch", "eval_batch", "warmup", "patience", "adamw", "clip", "beam", "topk"):
            assert c[key] == base[key]
        best = read_mapping(old / "edge_results.json")
        assert best["epoch"] == read_mapping(old / "edge/done.json")["best"]["ndcg5"]["epoch"]
        assert best["sha256"] == sha256(old / "edge/best_ndcg5.pt")
        info["edge"][variant] = {k: best[k] for k in ("epoch", "sha256")}
        new = out / variant
        new.mkdir()
        for name in files:
            if sha256(old / name) != info["samples"][name]:
                raise ValueError("different samples")
            (new / name).symlink_to(d / name)
        if variant == "sid":
            share_sid(old, new, c)
        c.update(only_kind="cloud", cloud=base["cloud"], qwen_sha256=base["qwen_sha256"])
        save_json(new / "config.json", c)
        for r in range(1, 5):
            (out / f"{variant}_rt{r}").mkdir()
        print(variant, c.get("sizes"), c["cloud"], info["edge"][variant]["epoch"])
    save_json(out / "frozen.json", info)


def evaluate_edge(run, qwen):
    import torch
    from .rec_eval import check_checkpoint, load_model, evaluate
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    variant, rt = run.name.split("_rt")
    r = int(rt)
    assert variant in ("item", "sid") and r in range(1, 5)
    info = read_mapping(run.parent / "frozen.json")
    old = Path(info["source"]) / variant
    chosen = info["edge"][variant]
    file = old / "edge/best_ndcg5.pt"
    if sha256(file) != chosen["sha256"]:
        raise ValueError("edge checkpoint changed")
    for name in ("test.npz", "validation.npz"):
        if sha256(old / name) != info["samples"][name]:
            raise ValueError(name)
    cfg, model = load_model(old, "edge", qwen, init=False)
    saved = torch.load(file, map_location="cpu", weights_only=True)
    check_checkpoint(saved, cfg, "edge")
    assert saved["epoch"] == chosen["epoch"]
    model.load_state_dict(saved["model"])
    del saved
    with np.load(old / "test.npz") as t, np.load(old / "validation.npz") as v:
        h = view(t["h"], t["rt"], v["y"], r)
        y, u = t["y"], t["u"]
    batch = tuple(torch.as_tensor(x, device="cuda", dtype=torch.long) for x in (h, y, u))
    print("evaluating", variant, r, len(u), chosen["epoch"], flush=True)
    if variant == "sid":
        counts = run / "multiplicity.npy"
        if not counts.exists():
            counts.symlink_to(old / counts.name)
        if sha256(counts) != sha256(old / counts.name):
            raise ValueError("different collision groups")
    metrics = evaluate(model, cfg, batch, run, "predictions")
    with np.load(run / "predictions.npz") as pred:
        from .rec_report import values
        np.testing.assert_array_equal(pred["target"], y)
        np.testing.assert_array_equal(pred["user"], u)
        ids = pred["items"]
        assert ids.min() >= 0 and ids.max() <= cfg["items"]
        assert not ((ids[..., None] == h[:, None]) & (ids[..., None] > 0)).any()
        ordered = np.sort(ids, axis=1)
        assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, :-1] > 0)).any()
        rank = ((ids == y[:, None]) * np.arange(1, ids.shape[1]+1)).sum(1)
        np.testing.assert_array_equal(rank, pred["rank"])
        for key, score in values(rank).items():
            assert abs(metrics[key] - score.mean()) < 1e-10
    result = dict(**chosen, realtime=r, metrics=metrics, variant=variant,
                  repeated_target=int((h == y[:, None]).any(1).sum()))
    save_json(run / "result.tmp", result)
    (run / "result.tmp").replace(run / "result.json")
    print("verified", metrics["ndcg5"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--kind", choices=["edge"])
    p.add_argument("--qwen", type=Path, required=True)
    a = p.parse_args()
    if a.source:
        prepare(a.source, a.run, a.qwen)
    else:
        evaluate_edge(a.run, a.qwen)
