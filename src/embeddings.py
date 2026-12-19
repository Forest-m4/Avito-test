import numpy as np
import polars as pl
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from context import context_features
from metrics import starts

E5 = "intfloat/multilingual-e5-small"
MINILM = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Encoder:
    def __init__(self, path, pairs=False):
        self.pairs = pairs
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = 1536 if self.device == "cuda" else 64
        tokenizer = AutoTokenizer.from_pretrained(path)
        self.pad = tokenizer.pad_token_id
        self.tokenizer = tokenizer.backend_tokenizer
        self.tokenizer.enable_truncation(64)
        model = AutoModelForSequenceClassification if pairs else AutoModel
        self.model = model.from_pretrained(path, use_safetensors=True).eval()
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device)

    def forward(self, tokens):
        mask = (tokens != self.pad).long()
        output = self.model(input_ids=tokens, attention_mask=mask)
        if self.pairs:
            return output.logits.squeeze(-1).float()
        hidden = output.last_hidden_state.float() * mask.unsqueeze(-1)
        return normalize(hidden.sum(1), dim=1).half()

    @torch.inference_mode()
    def encode(self, texts):
        if self.pairs:
            result = np.empty(len(texts), dtype=np.float32)
        else:
            result = np.empty(
                (len(texts), self.model.config.hidden_size), dtype=np.float16
            )
        for start in range(0, len(texts), 30720):
            batch = self.tokenizer.encode_batch(texts[start : start + 30720])
            lengths = np.array([len(item.ids) for item in batch])
            order = np.argsort(lengths, kind="stable")
            for i in range(0, len(order), self.batch_size):
                ix = order[i : i + self.batch_size]
                width = (lengths[ix[-1]] + 3) // 4 * 4
                ids = np.full((len(ix), width), self.pad, dtype=np.int32)
                for j, k in enumerate(ix):
                    ids[j, : lengths[k]] = batch[k].ids
                tokens = torch.from_numpy(ids).to(self.device)
                result[start + ix] = self.forward(tokens).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Некорректный результат модели")
        return result


def unique_rows(rows, columns):
    keys = rows.select(columns)
    unique = keys.unique(maintain_order=True)
    indices = keys.join(
        unique.with_row_index(), on=columns, how="left", maintain_order="left"
    )
    return unique, indices["index"].to_numpy()


def similarities(group, queries, query_ids, titles, title_ids):
    first = starts(group)
    scores = np.empty((len(group), 2), dtype=np.float32)
    for i in range(0, len(first), 800):
        offsets = first[i : i + 800]
        end = first[i + 800] if i + 800 < len(first) else len(group)
        part = slice(offsets[0], end)
        vectors = titles[title_ids[part]].astype(np.float32)
        scores[part, 0] = (vectors * queries[query_ids[part]]).sum(1)
        centers = np.add.reduceat(vectors, offsets - offsets[0], axis=0)
        norms = np.linalg.norm(centers, axis=1)
        index = group[part] - i
        scores[part, 1] = (vectors * centers[index]).sum(1) / np.maximum(
            norms[index], 1e-8
        )
    return pl.DataFrame(scores, schema=["e5", "cent"], orient="row")


def score_pairs(rows, folder):
    path = folder / "mmarco"
    model = Encoder(path if path.is_dir() else MINILM, pairs=True)
    pairs, indices = unique_rows(rows, ["query", "title"])
    scores = model.encode(pairs.rows())
    return pl.Series("mm", scores[indices])


def semantic_features(rows, folder, basic):
    mm = score_pairs(rows, folder)
    encoder = Encoder(folder / "e5" if (folder / "e5").is_dir() else E5)
    q, query_ids = unique_rows(rows, ["query"])
    t, title_ids = unique_rows(rows, ["title"])
    queries = encoder.encode(["query: " + text for text in q["query"]])
    titles = encoder.encode(["passage: " + text for text in t["title"]])
    group = rows["search_id"].rle_id().to_numpy()
    scores = similarities(group, queries, query_ids, titles, title_ids)
    scores.insert_column(0, mm)
    return context_features(group, basic, scores, titles, title_ids)
