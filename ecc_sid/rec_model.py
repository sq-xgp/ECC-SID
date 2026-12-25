"""Independent, causal five-token generators. No shared weights or cross-model inputs."""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3Model
from safetensors.torch import load_file

from .preprocess import sha256


def make_trie(sid, sizes):
    # Rows point to valid children only. Final child values are one-based item IDs.
    children, parents = [], {(): 0}
    for level, size in enumerate(sizes):
        table = np.full((len(parents), size), -1, dtype=np.int64)
        new = {}
        for item, codes in enumerate(sid, 1):
            p = tuple(codes[:level])
            child = p + (codes[level],)
            target = new.setdefault(child, len(new))
            table[parents[p], codes[level]] = item if level + 1 == len(sizes) else target
        children.append(torch.from_numpy(table))
        parents = new
    if len(parents) != len(sid):
        raise ValueError("ambiguous SID")
    return children


def fp16_mlp(module, x):
    # Pretrained Qwen can exceed FP16 range in the gated product / down projection.
    gate, up = module.gate_proj(x), module.up_proj(x)
    with torch.autocast("cuda", enabled=False):
        return module.down_proj(module.act_fn(gate.float()) * up.float())


class Backbone(nn.Module):
    def __init__(self, cfg, kind, qwen, pretrained=True):
        super().__init__()
        self.kind = kind
        self.precision = cfg[kind].get("precision", "fp32")
        c = Qwen3Config.from_pretrained(qwen, local_files_only=True)
        if kind == "edge":
            for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                      "num_attention_heads", "num_key_value_heads", "head_dim"):
                setattr(c, k, cfg[kind][k])
            c.layer_types = ["full_attention"] * c.num_hidden_layers
        c.vocab_size = 1
        c._attn_implementation = "sdpa"
        self.core = Qwen3Model(c)
        self.core.embed_tokens = None
        if self.precision == "fp16":
            from types import MethodType
            for layer in self.core.layers:
                layer.mlp.forward = MethodType(fp16_mlp, layer.mlp)
        if kind == "cloud" and pretrained:
            file = Path(qwen) / "model.safetensors"
            if sha256(file) != cfg["qwen_sha256"]:
                raise ValueError("unexpected Qwen checkpoint")
            state = load_file(file)
            weights = {k.removeprefix("model."): v for k, v in state.items()
                       if k.startswith("model.") and k != "model.embed_tokens.weight"}
            self.core.load_state_dict(weights, strict=True)

    def prefill(self, tokens, cache=False):
        n = tokens.size(1)
        pos = torch.arange(n, device=tokens.device)
        active = tokens.ne(self.pad)
        mask = (pos[:, None] >= pos[None, :]) & active[:, None, :]
        return self.core(inputs_embeds=self.embedding(tokens),
                         attention_mask={"full_attention": mask[:, None]},
                         position_ids=(active.long().cumsum(1) - 1).clamp_min(0),
                         use_cache=cache)

class ItemModel(Backbone):
    """One learned vector per item. Row zero is padding and never a candidate."""
    def __init__(self, cfg, kind, qwen, pretrained=True):
        super().__init__(cfg, kind, qwen, pretrained)
        self.pad = 0
        self.embedding = nn.Embedding(cfg["items"] + 1, self.core.config.hidden_size, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def last(self, history):
        return self.prefill(history).last_hidden_state[:, -1]

    def score(self, history):
        return F.linear(self.last(history), self.embedding.weight[1:]).float()

    def forward(self, history, target):
        logits = self.score(history)
        loss = F.cross_entropy(logits, target - 1, reduction="none")
        return loss[:, None], [logits]


class Generator(Backbone):
    def __init__(self, cfg, kind, qwen, sid, pretrained=True):
        super().__init__(cfg, kind, qwen, pretrained)
        self.sizes = cfg["sizes"]
        raw = np.asarray(sid)
        if (len(self.sizes) != 5 or raw.ndim != 2 or raw.shape[1] != 5
                or raw.dtype.kind not in "iu" or (raw < 0).any() or (raw >= self.sizes).any()
                or cfg.get("k5", self.sizes[-1]) != self.sizes[-1]):
            raise ValueError("invalid SID vocabulary")
        c = self.core.config
        d = c.hidden_size
        self.pad = sum(self.sizes)
        self.embedding = nn.Embedding(self.pad + 1, d, padding_idx=self.pad)
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[self.pad].zero_()
        self.heads = nn.ModuleList(nn.Linear(d, n) for n in self.sizes)
        for layer in self.heads:
            nn.init.normal_(layer.weight, std=0.1 / math.sqrt(d))
            nn.init.zeros_(layer.bias)
        codes = torch.tensor(sid, dtype=torch.long)
        offsets = torch.tensor([0] + self.sizes[:-1]).cumsum(0)
        for key, tensor in {"codes": F.pad(codes, (0, 0, 1, 0)), "offsets": offsets,
                            "tokens": F.pad(codes + offsets, (0, 0, 1, 0), value=self.pad)}.items():
            self.register_buffer(key, tensor, persistent=False)
        for j, table in enumerate(make_trie(sid, self.sizes)):
            self.register_buffer(f"trie{j}", table, persistent=False)

    def forward(self, history, target):
        # The last history token predicts digit 1. Never feed the target's final digit.
        h = self.tokens[history].flatten(1)
        xx = torch.cat((h, self.tokens[target, :-1]), dim=1)
        z = self.prefill(xx).last_hidden_state[:, h.shape[1]-1:]
        logits = [head(z[:, j]).float() for j, head in enumerate(self.heads)]
        labels = self.codes[target]
        nll = torch.stack([F.cross_entropy(l, labels[:, j], reduction="none")
                           for j, l in enumerate(logits)], 1)
        return nll, logits

    @torch.no_grad()
    def beam(self, history, width, check=False):
        h = self.tokens[history].flatten(1)
        batch, n = h.shape
        pre = self.prefill(h, cache=True)
        hidden, kv = pre.last_hidden_state[:, -1:], pre.past_key_values
        nodes = h.new_zeros(batch, 1)
        scores = torch.zeros_like(nodes, dtype=torch.float)
        visible = (h != self.pad)[:, None]
        eye = torch.eye(width, dtype=torch.bool, device=h.device)[None].expand(batch, -1, -1)
        position = (h != self.pad).sum(1, keepdim=True).expand(-1, width)
        path = h.new_empty(batch, 1, 0)
        for j, (head, size) in enumerate(zip(self.heads, self.sizes)):
            children = getattr(self, f"trie{j}")[nodes]
            logits = head(hidden).float().masked_fill(children < 0, -torch.inf)
            joint = scores[:, :, None] + F.log_softmax(logits, dim=-1)
            flat = joint.flatten(1)
            ix = torch.argsort(flat, dim=1, descending=True, stable=True)[:, :width]
            scores = flat.gather(1, ix)
            parent, digit = ix // size, ix % size
            nodes = children.flatten(1).gather(1, ix)
            if j + 1 == len(self.heads):
                if check:
                    assert torch.isfinite(scores).all() and (nodes > 0).all()
                return nodes
            # One shared history, but each beam can attend only to its own ancestors.
            visible = torch.cat((visible.gather(1, parent[..., None].expand(-1, -1, visible.size(2))),
                                 eye), dim=2)
            token = digit + self.offsets[j]
            out = self.core(inputs_embeds=self.embedding(token),
                            attention_mask={"full_attention": visible[:, None]},
                            position_ids=position + j, past_key_values=kv, use_cache=True)
            hidden, kv = out.last_hidden_state, out.past_key_values
            if check:
                path = torch.cat((path.gather(1, parent[..., None].expand(-1, -1, j)),
                                  token[..., None]), dim=2)
                ref = torch.cat((h[:1].expand(width, -1), path[0]), dim=1)
                expected = self.prefill(ref).last_hidden_state[:, -1]
                torch.testing.assert_close(hidden[0], expected, rtol=0.002, atol=0.002)
        raise RuntimeError("empty SID")
