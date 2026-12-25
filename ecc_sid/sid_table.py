"""Deterministic 4+1 SID allocation for a frozen, one-row-per-item catalog."""
import hashlib
import json
from collections import Counter

from .preprocess import save_json, sha256


def add_digit(paths, names, size=None):
    if len(paths) != len(names) or len(set(names)) != len(names):
        raise ValueError("expected one original ID per catalog item")
    counts = Counter()
    result = [None] * len(paths)
    for i in sorted(range(len(paths)), key=names.__getitem__):
        key = tuple(paths[i])
        if size is not None and counts[key] >= size:
            raise ValueError("ambiguity digit overflows")
        result[i] = (*key, counts[key])
        counts[key] += 1
    if len(set(result)) != len(paths):
        raise ValueError("duplicate complete IDs")
    return result, counts


def allocate(codes, names, sizes):
    import numpy as np
    a = np.asarray(codes)
    if (len(sizes) != 4 or not len(names) or a.shape != (len(names), 4)
            or a.dtype.kind not in "iu" or (a < 0).any() or (a >= sizes).any()):
        raise ValueError("expected four valid semantic digits per catalog item")
    rows, counts = add_digit(a.tolist(), names)
    width = max(1, max(counts.values(), default=0))
    sizes = [*sizes, width]
    full = np.asarray(rows, dtype=np.min_scalar_type(max(sizes)-1))
    if (full[:, -1] >= width).any() or len(np.unique(full, axis=0)) != len(names):
        raise ValueError("invalid complete SID")
    freq = np.asarray([counts[tuple(row)] for row in a.tolist()], dtype=np.int32)
    return full, freq, sizes


def catalog_hash(names):
    text = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def freeze(out, cfg, names, codes, semantic_sizes, checkpoint_sha256, expected=None):
    """Write one local mapping consumed by both sides, leaving special tokens outside it."""
    import numpy as np
    full, freq, sizes = allocate(codes, names, semantic_sizes)
    if expected is not None and not np.array_equal(full, expected):
        raise ValueError("frozen full SID does not match the catalog")
    # Keep int32 representation for compatibility with original standalone exports.
    np.save(out / "sid.npy", full.astype(np.int32))
    np.save(out / "multiplicity.npy", freq)
    save_json(out / "original_ids.json", names)
    digest = sha256(out / "sid.npy")
    identity = dict(sizes=sizes, k5=sizes[-1], catalog_sha256=catalog_hash(names),
                    rq_sha256=checkpoint_sha256, sid_sha256=digest)
    cfg.update(identity)
    info = dict(**identity, sha256=digest, unique=len(names),
                semantic_unique=int((full[:, -1] == 0).sum()), affected=int((freq > 1).sum()),
                max_group=sizes[-1], fifth=np.bincount(full[:, -1].astype(int)).tolist())
    save_json(out / "sid.json", info)
    return info
