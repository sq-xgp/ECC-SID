"""Fixed-budget standalone wire format. All keys are dense and zero based."""
import torch
from torch.nn import functional as F

from .rec_eval import clean

# Each mode is a deployment choice negotiated before serving a request.
MODES = {"sid": ("prefix20",), "item": ("scored18", "ordered25")}


def layout(mode, t):
    if mode == "prefix20":
        depth = t.get("prefix_depth", 2)
        if depth not in (1, 2, 3):
            raise ValueError("expected 1 to 3 cloud digits")
        return t["prefix_count"], 6*depth, t["score_bits"]
    if mode == "scored20":
        return 20, 14, t["score_bits"]
    if mode == "scored18":
        return t["item_scored"], 14, t["score_bits"]
    if mode == "ordered25":
        return t["item_ordered"], 14, 0
    raise ValueError(mode)


def pack(keys, scores, mode, t):
    k, keybits, bits = layout(mode, t)
    if keys.size(1) != k:
        raise ValueError("wrong number of keys")
    if bits:
        levels = (1 << bits) - 1
        gap = (scores[:, :1] - scores) * (levels / t["log_gap"])
        code = gap.round().clamp(0, levels).long()
        keys = (keys << bits) | code
    shifts = torch.arange(keybits + bits, device=keys.device)
    binary = ((keys[..., None] >> shifts) & 1).flatten(1)
    pad = t["budget_bytes"] * 8 - binary.size(1)
    if pad < 0:
        raise ValueError("packet exceeds the byte budget")
    padded = F.pad(binary, (0, pad)).reshape(len(keys), -1, 8)
    return (padded << torch.arange(8, device=keys.device)).sum(2).byte()


def unpack(packet, mode, t):
    k, keybits, bits = layout(mode, t)
    if packet.dtype != torch.uint8 or packet.size(1) != t["budget_bytes"]:
        raise ValueError("invalid packet")
    device = packet.device
    binary = ((packet[..., None].long() >> torch.arange(8, device=device)) & 1).flatten(1)
    digits = binary[:, :k * (keybits + bits)].reshape(-1, k, keybits + bits)
    values = (digits << torch.arange(keybits + bits, device=device)).sum(-1)
    if bits:
        levels = (1 << bits) - 1
        return values >> bits, -(values & levels).float() * (t["log_gap"] / levels)
    ranks = torch.arange(1, k + 1, device=device, dtype=torch.float32)
    return values, -ranks.log()[None].expand_as(values)


def top(flat, k):
    ids = flat.argsort(dim=1, descending=True, stable=True)[:, :k]
    return ids, flat.gather(1, ids)


class BeamCache:
    """Read a causal history once and track the visible ancestors of each branch."""
    def __init__(self, model, hist, k):
        self.m = model
        self.k = k
        x = model.tokens[hist].flatten(1)
        z = model.prefill(x, cache=True)
        self.hidden = z.last_hidden_state[:, -1:]
        self.cache = z.past_key_values
        self.mask = x.ne(model.pad)[:, None]
        self.eye = torch.eye(k, device=x.device, dtype=torch.bool)[None].expand(len(x), -1, -1)
        self.positions = self.mask.sum(-1).expand(-1, k)
        self.nodes = x.new_zeros((len(x), 1))

    def logits(self, d):
        child = getattr(self.m, f"trie{d}")[self.nodes]
        logits = self.m.heads[d](self.hidden).float().masked_fill(child < 0, -torch.inf)
        return F.log_softmax(logits, -1), child

    def advance(self, d, parent, digit, node):
        self.nodes = node
        self.mask = torch.cat((self.mask.gather(1, parent[..., None].expand(-1, -1, self.mask.size(2))),
                               self.eye), dim=2)
        out = self.m.core(inputs_embeds=self.m.embedding(digit + self.m.offsets[d]),
                          attention_mask={"full_attention": self.mask[:, None]},
                          position_ids=self.positions + d, past_key_values=self.cache, use_cache=True)
        self.hidden, self.cache = out.last_hidden_state, out.past_key_values


def send(model, history, mode, t):
    k = layout(mode, t)[0]
    if mode != "prefix20":
        keys, scores = top(model.score(history), k)
    else:
        beam = BeamCache(model, history, k)
        depth = t.get("prefix_depth", 2)
        keys = beam.nodes
        scores = torch.zeros_like(keys, dtype=torch.float32)
        for d in range(depth):
            lp, child = beam.logits(d)
            ix, scores = top((scores[..., None]+lp).flatten(1), k)
            parent, digit = ix // 64, ix % 64
            keys = keys.gather(1, parent)*64 + digit
            if d+1 < depth:
                beam.advance(d, parent, digit, child.flatten(1).gather(1, ix))
    return pack(keys, scores, mode, t)


def continue_sid(model, hist, keys, prior, alpha, depth=2):
    k = keys.size(1)
    beam = BeamCache(model, hist, k)
    identity = torch.arange(k, device=keys.device)[None].expand_as(keys)
    lp = torch.zeros_like(prior)
    # Teacher-force exactly the received prefixes and score every digit on the edge.
    for d in range(depth):
        digit = (keys >> (6*(depth-1-d))) & 63
        parent = identity if d else torch.zeros_like(keys)
        probs, child = beam.logits(d)
        ix = parent*64 + digit
        lp = lp + probs.flatten(1).gather(1, ix)
        beam.advance(d, parent, digit, child.flatten(1).gather(1, ix))
    score = (1-alpha)*lp + alpha*prior
    for d in range(depth, len(model.sizes)):
        digit_logp, child = beam.logits(d)
        ix, score = top((digit_logp + score[..., None]).flatten(1), k)
        node = child.flatten(1).gather(1, ix)
        if d + 1 == len(model.sizes):
            return node
        size = model.sizes[d]
        beam.advance(d, ix // size, ix % size, node)
    raise ValueError("empty SID suffix")


def fusion_weight(policy, hist, keys, prior):
    """A future callable can return one differentiable weight per request, without labels."""
    if not callable(policy):
        return policy
    weight = policy(hist, keys, prior)
    if not isinstance(weight, torch.Tensor) or weight.shape not in ((len(hist),), (len(hist), 1)):
        raise ValueError("expected one weight per request")
    if not ((weight >= 0) & (weight <= 1)).all():
        raise ValueError("invalid cloud weight")
    return weight.to(prior).reshape(-1, 1)


def receive(model, hist, packet, mode, alpha, cfg):
    keys, prior = unpack(packet, mode, cfg["transport"])
    alpha = fusion_weight(alpha, hist, keys, prior)
    if mode == "prefix20":
        ids = continue_sid(model, hist, keys, prior, alpha, cfg["transport"].get("prefix_depth", 2))
    else:
        z = model.last(hist)
        item_ids = keys + 1
        local = (model.embedding(item_ids) * z[:, None]).sum(-1).float()
        # Subtracting a log normalizer per user is immaterial for ranking.
        order, _ = top(alpha * prior + (1 - alpha) * local, cfg["topk"])
        ids = item_ids.gather(1, order)
    return clean(ids[:, :cfg["topk"]], hist)


def standalone(model, hist, cfg):
    if cfg["representation"] == "sid":
        ids = model.beam(hist, cfg["beam"])
    else:
        ids = top(model.score(hist), cfg["topk"])[0] + 1
    return clean(ids, hist)
