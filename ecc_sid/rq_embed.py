"""Encode static item content with frozen, local transformer weights."""
import argparse
from pathlib import Path

from .datasets import read_mapping
from .rq_data import text_encoder
from .preprocess import save_json, sha256


def pool(hidden, mask, method):
    import torch
    if method == "masked_mean_l2_sqrt_dim":
        active = mask.unsqueeze(-1)
        x = (hidden * active).sum(1) / active.sum(1).clamp_min(1)
    elif method == "cls_l2_sqrt_dim":
        x = hidden[:, 0]
    elif method == "last_l2_sqrt_dim":
        last = (mask * torch.arange(mask.size(1), device=mask.device)).amax(dim=1)
        x = hidden[torch.arange(len(hidden), device=hidden.device), last]
    else:
        raise ValueError(f"unsupported pooling {method}")
    return torch.nn.functional.normalize(x.float()) * hidden.size(-1)**0.5


def main():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model-dir", "--bert", dest="model_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpus", type=int, default=1, help="parallel frozen encoders")
    args = parser.parse_args()
    if args.gpus < 1 or (args.gpus > 1 and (args.device != "cuda" or args.gpus > torch.cuda.device_count())):
        parser.error("expected one device or enough visible GPUs")
    run = args.run
    cfg = read_mapping(run / "config.json")
    b = text_encoder(cfg)
    if (run / "embedding.json").exists():
        raise FileExistsError("embeddings already generated")
    if sha256(args.model_dir / "model.safetensors") != b["weights_sha256"]:
        raise ValueError("text encoder hash mismatch")
    texts = read_mapping(run / "input.json")["texts"]
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True,
                                      use_safetensors=True).to(args.device).eval()
    if model.config.hidden_size != b["dimension"]:
        raise ValueError("text encoder output dimension differs from the configured RQ input")
    if args.gpus > 1:
        # Frozen inference only. Keep training batch sizes independent of device count.
        model = torch.nn.DataParallel(model, device_ids=list(range(args.gpus)))
    block_size = b["batch_size"] * args.gpus
    blocks, unique = [], set()
    with torch.inference_mode():
        for i in range(0, len(texts), block_size):
            tokens = tokenizer(texts[i:i + block_size], padding=True, truncation=True,
                               max_length=b["max_length"], return_tensors="pt")
            unique.update(tuple(row[mask.bool()].tolist()) for row, mask in
                          zip(tokens.input_ids, tokens.attention_mask))
            tokens = tokens.to(args.device)
            hidden = model(**tokens, return_dict=False)[0]
            blocks.append(pool(hidden, tokens.attention_mask, b["pooling"]).cpu())
    x = torch.cat(blocks)
    if x.shape != (cfg["items"], b["dimension"]) or not torch.isfinite(x).all():
        raise ValueError("invalid embedding tensor")
    np.save(run / "embedding.npy", x.numpy())
    summary = dict(model_id=b.get("model_id", "bert"), revision=b.get("revision"),
                   device=args.device, devices=args.gpus, pooling=b["pooling"], shape=list(x.shape), unique_tokens=len(unique), unique_texts=len(set(texts)),
                   sha256=sha256(run / "embedding.npy"), input_sha256=sha256(run / "input.json"),
                   config_sha256=sha256(run / "config.json"))
    save_json(run / "embedding.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
