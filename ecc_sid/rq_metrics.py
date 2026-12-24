"""Separate bests, one shared patience counter, and catalog diagnostics."""
import math

MONITORS = {"loss": "val_loss", "recon": "val_recon", "collision": "collision_rate"}


def update_bests(best, stale, metrics, epoch):
    changed = []
    for key, metric in MONITORS.items():
        value = metrics[metric]
        if not math.isfinite(value):
            raise ValueError(f"nonfinite {metric}")
        if key not in best or value < best[key]["value"]:
            best[key] = dict(epoch=epoch, value=value)
            changed.append(key)
    return changed, 0 if changed else stale + 1


def codebook_sizes(rq):
    """A list determines depth and per-level cardinalities. Accept old runs too."""
    if "codebook_sizes" in rq:
        if "codebook_size" in rq or "num_quantizers" in rq:
            raise ValueError("specify only codebook_sizes for per-level sizes")
        sizes = rq["codebook_sizes"]
    else:
        sizes = [rq["codebook_size"]] * rq["num_quantizers"]
    if not isinstance(sizes, list) or not sizes or any(type(k) is not int or k < 1 for k in sizes):
        raise ValueError("expected one positive integer per codebook")
    return sizes


def catalog_stats(indices, sizes):
    import numpy as np

    if indices.ndim != 2 or indices.shape[1] != len(sizes) or not len(indices):
        raise ValueError("unexpected SID shape")
    prefix = np.zeros(len(indices), dtype=np.int64)
    usage, perplexity, unique = [], [], []
    for layer, size in zip(indices.T, sizes):
        if layer.min() < 0 or layer.max() >= size:
            raise ValueError("invalid code index")
        counts = np.bincount(layer, minlength=size)
        p = counts[counts > 0] / len(indices)
        usage.append(len(p))
        perplexity.append(float(np.exp(-np.sum(p * np.log(p)))))
        _, prefix, buckets = np.unique(prefix * size + layer, return_inverse=True,
                                       return_counts=True)
        unique.append(len(buckets))
    return dict(collision_rate=(len(indices) - len(buckets)) / len(indices),
                items=len(indices), unique_sid=len(buckets), unique_prefix=unique,
                affected=int(buckets[buckets > 1].sum()), largest=int(buckets.max()),
                usage=usage, perplexity=perplexity)
