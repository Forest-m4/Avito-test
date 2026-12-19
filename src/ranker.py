import numpy as np
import torch
from torch import nn

RUNS = [
    (100, True, 0.25, 1.7),
    (120, False, 0.25, 1.45),
    (282, True, 0.30, 2.0),
    (391, False, 0.22, 1.7),
]


class Ranker(nn.Module):
    def __init__(self, width, categories, pooled, dropout):
        super().__init__()
        self.pooled = pooled
        self.category = nn.Embedding(categories, 12)
        self.encoder = nn.Sequential(
            nn.Linear(width + 12, 160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, 80),
            nn.SiLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(160 if pooled else 80, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, category, mask):
        h = self.encoder(torch.cat([x, self.category(category)], -1))
        if self.pooled:
            valid = mask.unsqueeze(-1)
            mean = (h * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
            h = torch.cat([h, mean.expand_as(h)], -1)
        return self.score(h).squeeze(-1).masked_fill(~mask, -1e5)


@torch.inference_mode()
def predict(model, data, batches):
    model.eval()
    scores = torch.empty(len(data.x), device=data.x.device)
    for index, mask in batches:
        logits = model(data.x[index], data.category[index], mask)
        scores[index[mask]] = logits[mask]
    return scores.cpu().numpy()


def train_ranker(train, other, seed, pooled, dropout, scale):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    device = train.x.device
    categories = max(120, int(train.category.max()) + 1, int(other.category.max()) + 1)
    model = Ranker(train.x.size(1), categories, pooled, dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0022, weight_decay=0.025, fused=device.type == "cuda"
    )
    weight = train.weights(scale)
    batches = other.batches(384)
    scores = []
    for epoch in range(1, 9):
        model.train()
        for index, mask in train.batches(128, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train.x[index], train.category[index], mask)
            loss = -(logits.log_softmax(1) * weight[index] * mask).sum() / len(index)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        if epoch >= 3:
            scores.append(predict(model, other, batches))
    return np.mean(scores, axis=0)


def rank(train, other):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    scores = [train_ranker(train, other, *run) for run in RUNS]
    return np.mean(scores, axis=0)
