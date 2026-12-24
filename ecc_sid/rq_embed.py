"""Encode static item content with frozen, local BERT weights."""
import argparse
from pathlib import Path

from .datasets import read_mapping
from .preprocess import save_json, sha256


def main():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bert", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run = args.run
    cfg = read_mapping(run / "config.json")
    b = cfg["bert"]
    if (run / "embedding.json").exists():
        raise FileExistsError("embeddings already generated")
    if sha256(args.bert / "model.safetensors") != b["weights_sha256"]:
        raise ValueError("wrong BERT weights")
    texts = read_mapping(run / "input.json")["texts"]
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(args.bert, local_files_only=True)
    model = AutoModel.from_pretrained(args.bert, local_files_only=True,
                                      use_safetensors=True).to(args.device).eval()
    blocks, unique = [], set()
    with torch.inference_mode():
        for i in range(0, len(texts), b["batch_size"]):
            tokens = tokenizer(texts[i:i + b["batch_size"]], padding=True, truncation=True,
                               max_length=b["max_length"], return_tensors="pt")
            unique.update(tuple(row[mask.bool()].tolist()) for row, mask in
                          zip(tokens.input_ids, tokens.attention_mask))
            tokens = tokens.to(args.device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            blocks.append((torch.nn.functional.normalize(mean) * b["dimension"]**0.5).cpu())
    x = torch.cat(blocks)
    if x.shape != (cfg["items"], b["dimension"]) or not torch.isfinite(x).all():
        raise ValueError("invalid embedding tensor")
    np.save(run / "embedding.npy", x.numpy())
    summary = dict(shape=list(x.shape), unique_tokens=len(unique), unique_texts=len(set(texts)),
                   sha256=sha256(run / "embedding.npy"), input_sha256=sha256(run / "input.json"),
                   config_sha256=sha256(run / "config.json"))
    save_json(run / "embedding.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
