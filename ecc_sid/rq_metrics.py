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


def catalog_stats(indices, size):
    import numpy as np

    prefix = np.zeros(len(indices), dtype=np.int64)
    usage, perplexity, unique = [], [], []
    for layer in indices.T:
        counts = np.bincount(layer, minlength=size)
        p = counts[counts > 0] / len(indices)
        usage.append(len(p))
        perplexity.append(float(np.exp(-np.sum(p * np.log(p)))))
        prefix = prefix * size + layer
        _, buckets = np.unique(prefix, return_counts=True)
        unique.append(len(buckets))
    return dict(collision_rate=(len(indices) - len(buckets)) / len(indices),
                items=len(indices), unique_sid=len(buckets), unique_prefix=unique,
                affected=int(buckets[buckets > 1].sum()), largest=int(buckets.max()),
                usage=usage, perplexity=perplexity)
