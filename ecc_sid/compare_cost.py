"""Isolated batch-one timings and dense FP32 matmul accounting."""
import time
import numpy as np
import torch
from .compare_wire import layout, receive, send, standalone


def resources(model):
    params = list(model.parameters())
    # Persistent SID lookup tables, including child rows and per-item encodings.
    lookup = [v for k, v in model.named_buffers()
              if k in ("tokens", "codes", "offsets") or k.startswith("trie")]
    return dict(parameters=sum(p.numel() for p in params),
                parameter_bytes=sum(p.numel()*p.element_size() for p in params),
                lookup_bytes=sum(p.numel()*p.element_size() for p in lookup))


def flops(model, cfg, mode):
    """Dense projections, FFN, attention QK and AV, and output logits, FMA = 2."""
    c = model.core.config
    d, q, kv = c.hidden_size, c.num_attention_heads*c.head_dim, c.num_key_value_heads*c.head_dim
    if cfg["representation"] == "sid":
        sizes = cfg["sizes"]
        history = cfg["history"] * len(sizes)
        k = cfg["beam"]
        # Prefill plus four batches of 20 states (including the two received digits).
        calls = [(history, history)] + [(k, history + j*k) for j in range(1, len(sizes))]
        head_macs = d * (sizes[0] + k*sum(sizes[1:]))
    else:
        history = cfg["history"]
        calls = [(history, history)]
        candidates = cfg["items"] if mode == "independent" else layout(mode, cfg["transport"])[0]
        head_macs = d * candidates
    projection_macs = 2*d*(q+kv) + 3*d*c.intermediate_size
    macs = sum(n*projection_macs + 2*n*m*q for n, m in calls)
    return 2*(c.num_hidden_layers*macs + head_macs)


def timing(fn, n=200, warm=20):
    for i in range(warm):
        fn(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_bytes = torch.cuda.memory_allocated()
    times = []
    for i in range(n):
        start = time.perf_counter_ns()
        fn(i)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start)/1e6)
    return dict(n=n, warmup=warm, p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)), mean_ms=float(np.mean(times)),
                extra_peak_bytes=torch.cuda.max_memory_allocated()-start_bytes)


@torch.inference_mode()
def bench(cloud, edge, cfg, h, rt, packets, selections):
    stats = {"cloud": resources(cloud), "edge": resources(edge),
             "gpu": torch.cuda.get_device_name(), "batch_size": 1}
    idx = torch.as_tensor(np.random.default_rng(cfg["seed"]).permutation(len(h))[:200],
                          device=h.device)
    h, rt = h[idx], rt[idx]
    torch.cuda.synchronize()
    for x, label in [(h, "history"), (rt, "realtime")]:
        stats[label] = dict(edge_flops=flops(edge, cfg, "independent"))
        for model in [edge, cloud]:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.precision == "bf16"):
                stats[label][model.kind] = timing(lambda i: standalone(model, x[i:i+1], cfg))
    for mode, alpha in selections.items():
        wire = packets[mode][idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cloud.precision == "bf16"):
            down = timing(lambda i: send(cloud, h[i:i+1], mode, cfg["transport"]))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=edge.precision == "bf16"):
            rerank = timing(lambda i: receive(edge, rt[i:i+1], wire[i:i+1], mode, alpha, cfg))
        stats[mode] = dict(cloud=down, edge=rerank, edge_flops=flops(edge, cfg, mode))
    return stats
