"""MIND-small as full-catalog next-click prediction, distinct from impression ranking."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import shutil

from .datasets import ROOT, catalog, read_mapping, resolve_files
from .preprocess import save_json, sha256
from .sequences import padded


def read_logs(raw, minimum):
    sources = resolve_files(catalog()["mind_small"], raw)
    news, histories, events = {}, {}, defaultdict(list)
    users, ties = [], 0
    for split in ("train", "dev"):
        with sources[split + "_news"][0].open(encoding="utf8") as f:
            for line in f:
                article, cat, subcat, title, abstract, *_ = line.rstrip("\n").split("\t")
                news.setdefault(article, " ".join(" ".join([title, cat, subcat, abstract]).split()))
        unique = set()
        with sources[split + "_behaviors"][0].open(encoding="utf8") as f:
            for line in f:
                _, user, stamp, history, labels = line.rstrip("\n").split("\t")
                unique.add(user)
                if histories.setdefault(user, history) != history:
                    raise ValueError("inconsistent history snapshots")
                stamp = datetime.strptime(stamp, "%m/%d/%Y %I:%M:%S %p")
                clicked = [x[:-2] for x in labels.split() if x.endswith("-1")]
                events[user].extend((stamp, article) for article in clicked)
        users.append(len(unique))
    sequences = {}
    for user in sorted(histories):
        # Stable sort preserves file, row and impression order for timestamp ties.
        timed = sorted(events[user], key=lambda t: t[0])
        seq = histories[user].split() + [article for _, article in timed]
        if len(seq) >= minimum:
            sequences[user] = seq
            ties += int(len(timed) > 1 and timed[-2][0] == timed[-1][0])
    stats = dict(raw_users=len(histories), users_per_split=users, users=len(sequences),
                 tied_final_timestamp=ties, clicks=sum(map(len, sequences.values())),
                 source_sha256={k: sha256(v[0]) for k, v in sources.items()})
    return sequences, news, stats


def samples(seq, width, r):
    cut = len(seq)-6
    if cut < 2 or not 1 <= r <= min(5, width):
        raise ValueError("need training pairs, one validation and five test events")
    for i in range(1, cut):
        yield "train", padded(seq[:i], width), seq[i], None
    base = padded(seq[:cut], width)
    yield "validation", base, seq[cut], None
    yield "test", base, seq[-1], padded(seq[:cut+r], width)


def prepare(raw, run, cfg):
    import numpy as np
    width, r = cfg["history"], cfg["realtime"]
    sequences, news, stats = read_logs(raw, cfg["minimum"])
    names = sorted({a for seq in sequences.values() for a in seq})
    items = {a: i for i, a in enumerate(names, 1)}
    texts = [news[name] for name in names]
    if not all(texts):
        raise ValueError("missing article content")
    d, rq = run / "samples", run / "rq"
    d.mkdir(parents=True)
    rq.mkdir()
    save_json(d / "items.json", items)
    save_json(d / "users.json", list(sequences))
    n = len(sequences)
    counts = dict(train=stats["clicks"] - n*7, validation=n, test=n)
    data = {k: dict(h=np.empty((v, width), np.int32), y=np.empty(v, np.int32),
                    u=np.empty(v, np.int32)) for k, v in counts.items()}
    data["test"]["rt"] = np.empty((n, width), np.int32)
    seen = set()
    offset = dict.fromkeys(counts, 0)
    for user, seq in enumerate(sequences.values(), 1):
        ids = [items[x] for x in seq]
        seen.update(ids[:-6])
        for split, h, y, rt in samples(ids, width, r):
            j = offset[split]
            z = data[split]
            z["u"][j], z["y"][j], z["h"][j] = user, y, h
            if rt is not None:
                z["rt"][j] = rt
            offset[split] += 1
    if offset != counts:
        raise ValueError("row count mismatch")
    for split, z in data.items():
        np.savez_compressed(d / f"{split}.npz", **z)
    t = data["test"]
    stats.update(items=len(items), seen_items=len(seen), samples=counts, config=cfg,
                 unseen_targets=sum(int(y) not in seen for y in t["y"]),
                 repeat_targets={k: int((t[k] == t["y"][:, None]).any(1).sum()) for k in ["h", "rt"]},
                 output_sha256={p.name: sha256(p) for p in d.iterdir()})
    save_json(d / "manifest.json", stats)
    rc = read_mapping(ROOT / cfg["rq_template"])
    rc.update(dataset="mind_small", preprocessed=str(d.resolve()), items=len(names),
              seen_items=len(seen), validation_items=round(len(seen)*0.1))
    rc["text_encoder"]["fields"] = ["title", "category", "subcategory", "abstract"]
    save_json(rq / "config.json", rc)
    save_json(rq / "input.json", dict(texts=texts, seen=sorted(seen),
                                       source_hash=sha256(d / "manifest.json")))
    print(stats, flush=True)


def recommendation(run, representation):
    d, out = run / "samples", run / representation
    meta = read_mapping(d / "manifest.json")
    spec = meta["config"]
    base = read_mapping(ROOT / spec["rec_template"])
    cfg = {k: base[k] for k in ("seed", "batch", "eval_batch", "beam", "topk", "warmup",
                                "clip", "patience", "adamw", "edge")}
    cfg["edge"]["precision"] = spec["edge_precision"]
    cfg.update(dataset="mind_small", items=meta["items"], representation=representation,
               history=spec["history"], realtime=spec["realtime"], only_kind="edge")
    out.mkdir()
    for file in ("train.npz", "validation.npz", "test.npz", "items.json"):
        if sha256(d / file) != meta["output_sha256"][file]:
            raise ValueError(file)
        if file.endswith(".npz"):
            shutil.copyfile(d / file, out / file)
    if representation == "sid":
        from .rec_variant import attach_sid
        items = read_mapping(d / "items.json")
        attach_sid(out, cfg, run / "rq", sorted(items, key=items.get))
    save_json(out / "config.json", cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--config", type=Path, default=ROOT / "configs/preprocess/mind_small.json")
    p.add_argument("--role", choices=["sid", "item"])
    a = p.parse_args()
    if a.role:
        recommendation(a.run, a.role)
    elif a.raw:
        prepare(a.raw, a.run, read_mapping(a.config))
    else:
        p.error("specify --raw for preprocessing or --role for recommendation")
