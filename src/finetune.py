import math

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from embeddings import MINILM


class Reranker(nn.Module):
    def __init__(self, path, width, pad):
        super().__init__()
        self.pad = pad
        self.encoder = AutoModel.from_pretrained(
            path, add_pooling_layer=False, use_safetensors=True
        )
        self.encoder.embeddings.requires_grad_(False)
        for layer in self.encoder.encoder.layer[:5]:
            layer.requires_grad_(False)

        self.numeric = nn.Sequential(
            nn.Linear(width, 112),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(112, 64),
            nn.SiLU(),
        )
        hidden = self.encoder.config.hidden_size
        self.text = nn.Sequential(
            nn.LayerNorm(hidden), nn.Dropout(0.18), nn.Linear(hidden, 64), nn.SiLU()
        )
        self.joint = nn.Sequential(
            nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.18), nn.Linear(64, 1)
        )
        self.aux = nn.Linear(64, 1)

    def forward(self, tokens, x):
        bf16 = tokens.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
            mask = (tokens != self.pad).long()
            hidden = self.encoder(
                input_ids=tokens, attention_mask=mask
            ).last_hidden_state
            text = self.text(hidden[:, 0])
            joint = self.joint(torch.cat([text, self.numeric(x)], dim=1))
            aux = self.aux(text)
        return joint[:, 0].float(), aux[:, 0].float()


def tokenize(rows, tokenizer, device):
    result = np.empty((len(rows), 36), dtype=np.int32)
    pairs = rows.select("query", "title")
    for i, block in enumerate(pairs.iter_slices(10000)):
        encoded = tokenizer.backend_tokenizer.encode_batch(block.rows())
        start = i * 10000
        result[start : start + len(block)] = [item.ids[:36] for item in encoded]
    return torch.as_tensor(result, device=device), (
        result != tokenizer.pad_token_id
    ).sum(1)


def sample_pairs(groups, positives, lengths, rng):
    rng.shuffle(positives)
    group = groups.g[positives]
    offsets = rng.integers(0, groups.n[group, None] - 1, size=(len(group), 4))
    others = groups.st[group, None] + offsets
    indices = np.column_stack([positives, others + (others >= positives[:, None])])
    sizes = lengths[indices].max(1)
    order = np.argsort(sizes, kind="stable")
    return indices[order], (sizes[order] + 3) // 4 * 4


@torch.inference_mode()
def predict(model, tokens, lengths, x):
    model.eval()
    scores = torch.empty((2, len(x)), device=x.device)
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(x), 1536):
        batch = order[start : start + 1536]
        width = int((lengths[batch].max() + 3) // 4 * 4)
        ix = torch.as_tensor(batch, device=x.device)
        joint, text = model(tokens[ix, :width], x[ix])
        scores[0, ix] = joint
        scores[1, ix] = text
    return scores.cpu().numpy()


def finetune(train, candidate, rows, other, folder):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(422)
    rng = np.random.default_rng(422)
    device = train.x.device
    path = folder / "mmarco" if (folder / "mmarco").is_dir() else MINILM
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.backend_tokenizer.enable_truncation(48)
    tokenizer.backend_tokenizer.enable_padding(
        length=48, pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token
    )
    tokens, lengths = tokenize(rows, tokenizer, device)
    model = Reranker(path, train.x.size(1), tokenizer.pad_token_id).to(device)
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    heads = [p for k, p in model.named_parameters() if not k.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [{"params": encoder}, {"params": heads}],
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    g = train.groups
    positives = np.flatnonzero((g.y > 0) & (g.n[g.g] > 1))
    if not len(positives):
        raise ValueError("Нет выдач с действием и хотя бы двумя объявлениями")
    weights = train.weights(1.35)
    for epoch in range(2):
        model.train()
        indices, widths = sample_pairs(g, positives, lengths, rng)
        indices = torch.as_tensor(indices, device=device)
        starts = np.arange(0, len(indices), 112)
        rng.shuffle(starts)
        for step, i in enumerate(starts):
            progress = (epoch + step / len(starts)) / 2
            warmup = min(1.0, 0.04 + progress * 12)
            scale = warmup * (0.25 + 0.75 * (1 + math.cos(math.pi * progress)) / 2)
            optimizer.param_groups[0]["lr"] = scale * 1.6e-5
            optimizer.param_groups[1]["lr"] = scale * 2.7e-3
            batch = indices[i : i + 112]
            ix = batch.flatten()
            width = int(widths[i : i + 112].max())
            optimizer.zero_grad(set_to_none=True)
            joint, text = model(tokens[ix, :width], train.x[ix])
            joint = joint.view_as(batch).log_softmax(1)[:, 0]
            text = text.view_as(batch).log_softmax(1)[:, 0]
            loss = -((joint + 0.22 * text) * weights[batch[:, 0]]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    tokens, lengths = tokenize(other, tokenizer, device)
    return predict(model, tokens, lengths, candidate.x)
