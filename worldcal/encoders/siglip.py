"""SigLIP 2 text embeddings of prompts and instructions (the prompt and instruction contexts).

google/siglip2-base-patch16-224 at a fixed revision, fp32; each text lowercased, padded and truncated to 64 tokens;
the text features (768 numbers) of the model.
"""
from __future__ import annotations

import numpy as np
import torch

REPO = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MAX_LEN, BATCH = 64, 256


@torch.no_grad()
def embed(texts: list[str], device) -> np.ndarray:
    """float32 [len(texts), 768]; each distinct text is encoded once."""
    from transformers import AutoModel, AutoTokenizer

    texts = [t.lower() for t in texts]
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    model = AutoModel.from_pretrained(REPO, revision=REVISION, dtype=torch.float32).eval().to(device)
    uniq = sorted(set(texts))
    at = {t: i for i, t in enumerate(uniq)}
    out = []
    for i in range(0, len(uniq), BATCH):
        x = tok(uniq[i:i + BATCH], padding="max_length", truncation=True, max_length=MAX_LEN,
                return_tensors="pt").to(device)
        e = model.get_text_features(input_ids=x["input_ids"])
        out.append(getattr(e, "pooler_output", e).float().cpu().numpy())
    return np.concatenate(out)[[at[t] for t in texts]].astype(np.float32)
