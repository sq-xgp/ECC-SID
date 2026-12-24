"""Prepare Beauty 5-Core interactions, item metadata and next-item samples."""
import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory

from .datasets import ROOT, catalog, read_mapping, resolve_files
from .sequences import Event, day_cuts, next_items, partition, fixed_prefix, utc_day

SPLITS = ("train", "validation", "test")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def read_reviews(path, out, expected):
    raw = []
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line, s in enumerate(f, 1):
            row = json.loads(s)
            raw.append((row["reviewerID"], row["asin"], int(row["unixReviewTime"]), line))
    users = {u: i for i, u in enumerate(sorted({r[0] for r in raw}), 1)}
    items = {a: i for i, a in enumerate(sorted({r[1] for r in raw}), 1)}
    counts = dict(users=len(users), items=len(items), events=len(raw))
    if counts != expected:
        raise ValueError(f"unexpected Beauty snapshot: {counts}")
    save_json(out / "users.json", users)
    save_json(out / "items.json", items)
    return [Event(users[u], items[a], t, n) for u, a, t, n in raw], items


def metadata(path, items):
    result = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for s in f:
            row = ast.literal_eval(s)
            item = items.get(row["asin"])
            if item is None:
                continue
            if item in result:
                raise ValueError(f"duplicate metadata for item {item}")
            result[item] = dict(item_id=item, asin=row["asin"], title=row.get("title"),
                                brand=row.get("brand"), description=row.get("description"),
                                categories=row.get("categories"))
    if len(result) != len(items):
        raise ValueError("incomplete metadata")
    return [result[i] for i in sorted(result)]


def lengths(values):
    if not values:
        return None
    return dict(mean=round(sum(values) / len(values), 4), median=median(values),
                min=min(values), max=max(values), counts=dict(sorted(Counter(values).items())))


def describe(groups, total):
    events = [e for seq in groups.values() for e in seq]
    times = [e.timestamp for e in events]
    return dict(start=utc_day(min(times)), end=utc_day(max(times)),
                events=len(events), event_pct=round(len(events) * 100 / total, 4),
                users=len(groups), items=len({e.item for e in events}))


def describe_test(groups, rows, seen, trained, rt):
    return dict(
        realtime_length=rt, minimum_split_events=rt + 1,
        exactly_minimum=sum(len(seq) == rt + 1 for seq in groups.values()),
        samples=len(rows), excluded_short=len(groups) - len(rows),
        no_train_history=sum(r["train_count"] == 0 for r in rows),
        with_min_history=sum(r["is_main"] for r in rows),
        distinct_targets=len({r["target"] for r in rows}),
        target_never_in_train=sum(r["target"] not in seen for r in rows),
        target_never_supervised=sum(r["target"] not in trained for r in rows),
        same_day_as_latest=sum(r["same_day_as_latest"] for r in rows),
        cloud_length=lengths([r["cloud_length"] for r in rows]),
        edge_length=lengths([r["edge_length"] for r in rows]),
        unused_after_target=sum(max(0, len(groups[r["user_id"]]) - r["realtime_length"] - 1)
                                for r in rows))


def prepare(cfg, root, out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def save(name, rows, schema=None):
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out / (name + ".parquet"), compression="zstd")

    files = resolve_files(catalog()[cfg["dataset"]], root)
    for key, expected in cfg["sha256"].items():
        if sha256(files[key][0]) != expected:
            raise ValueError(f"unexpected SHA-256 for {key}")
    events, items = read_reviews(files["reviews"][0], out, cfg["expected"])
    width, rt, minimum = (cfg[k] for k in ("history_length", "realtime_length", "min_history"))
    cuts = day_cuts(events, cfg["split_percent"])
    parts = partition(events, cuts)
    stats = dict(cfg["expected"], cuts_utc=list(map(utc_day, cuts)),
                 history_length=width,
                 repeated_user_item=len(events) - len({(e.user, e.item) for e in events}))
    stats.update({k: describe(p, len(events)) for k, p in zip(SPLITS, parts)})
    save("interactions", [
        dict(user_id=e.user, item_id=e.item, timestamp=e.timestamp, line=e.line, split=k)
        for k, p in zip(SPLITS, parts) for seq in p.values() for e in seq])
    train, val, test = parts
    seen = {e.item for seq in train.values() for e in seq}
    rows = list(next_items(train, width, skip=minimum))
    trained = {r["target"] for r in rows}
    stats["train"].update(samples=len(rows), distinct_targets=len(trained),
                          history_length=lengths([r["history_length"] for r in rows]))
    integer, history = pa.int32(), pa.list_(pa.int32(), width)
    common = [("user_id", integer), ("timestamp", pa.int64()), ("target_line", integer),
              ("target", integer)]
    sequence_schema = pa.schema(common + [("history", history), ("history_length", integer)])
    save("train", rows, sequence_schema)
    del rows
    rows = list(next_items(val, width, skip=0, prior=train))
    if len(rows) != stats["validation"]["events"]:
        raise ValueError("validation must cover every interaction")
    stats["validation"].update(
        samples=len(rows), distinct_targets=len({r["target"] for r in rows}),
        no_history=sum(r["history_length"] == 0 for r in rows),
        history_length=lengths([r["history_length"] for r in rows]),
        target_never_in_train=sum(r["target"] not in seen for r in rows),
        target_never_supervised=sum(r["target"] not in trained for r in rows))
    save("validation", rows, sequence_schema)
    schema = pa.schema(common + [
        ("train_count", integer), ("cloud_history", history), ("cloud_length", integer),
        ("realtime_items", pa.list_(integer)), ("realtime_length", integer),
        ("edge_history", history), ("edge_length", integer),
        ("same_day_as_latest", pa.bool_()), ("is_main", pa.bool_())])
    rows = list(fixed_prefix(train, test, width, rt, minimum))
    stats["test"].update(describe_test(test, rows, seen, trained, rt))
    save("test", rows, schema)

    meta = metadata(files["metadata"][0], items)
    save("item_metadata", meta)
    stats["metadata"] = dict(matched=len(meta), missing_title=sum(not r["title"] for r in meta))
    save_json(out / "statistics.json", stats)
    sources = [Path(__file__), Path(__file__).with_name("sequences.py"),
               Path(__file__).with_name("datasets.py")]
    save_json(out / "manifest.json", dict(
        config=cfg, python=platform.python_version(), pyarrow=pa.__version__,
        source_sha256={p.name: sha256(p) for p in sources},
        output_sha256={p.name: sha256(p) for p in sorted(out.iterdir())}))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["beauty"])
    parser.add_argument("--realtime-length", type=int)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = read_mapping(ROOT / "configs" / "preprocess" / f"{args.dataset}.json")
    if args.realtime_length is not None:
        cfg["realtime_length"] = args.realtime_length
    rt = cfg["realtime_length"]
    if type(rt) is not int or rt < 0 or not 1 <= cfg["min_history"] <= cfg["history_length"]:
        parser.error("invalid realtime length or history limits")
    root = args.root or read_mapping(ROOT / "paths.local.json")[args.dataset]
    out = args.output or ROOT / "data" / "processed" / args.dataset / f"rt{rt}"
    if out.exists():
        parser.error(f"{out} exists, select a new --output")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stats = prepare(cfg, root, Path(tmp))
        Path(tmp).rename(out)
    print(out)
    for k in SPLITS:
        print(k, stats[k]["samples"], "samples")


if __name__ == "__main__":
    main()
