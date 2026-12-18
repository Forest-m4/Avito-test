import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from rapidfuzz import fuzz

WORDS = re.compile("[a-zа-я]+|[0-9]+")
CYRILLIC = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
ROMANIZED = "a b v g d e e zh z i y k l m n o p r s t u f h c ch sh sh _ i _ e yu ya"
LATIN = str.maketrans(dict(zip(CYRILLIC, ROMANIZED.split(), strict=True)))


def translit(text):
    return (
        text.translate(LATIN)
        .replace("_", "")
        .replace("ph", "f")
        .replace("w", "v")
        .replace("ck", "k")
        .replace("c", "k")
        .replace("x", "ks")
        .replace("y", "i")
    )


def grams(text, size):
    return {text[i : i + size] for i in range(len(text) - size + 1)}


class Tokens:
    def __init__(self, text):
        self.words = WORDS.findall(text)
        self.flat = "".join(self.words)
        self.spaced = " ".join(self.words)
        self.latin = translit(self.flat)
        self.unique = set(self.words)
        self.numbers = {w for w in self.unique if w.isdigit()}
        self.parts = {
            "word": self.unique,
            "stem": {w[:4] for w in self.unique},
            "tri": grams(self.flat, 3),
            "lat": grams(self.latin, 3),
            "bi": grams(self.flat, 2),
            "lstm": {translit(w)[:4] for w in self.unique},
        }


@lru_cache(maxsize=2048)
def tokenize(text):
    return Tokens(text)


def compare(query, title):
    q, t = tokenize(query), tokenize(title)
    a, b = q.flat, t.flat
    result = {
        "tlen": len(b),
        "nt": len(t.words),
        "nu": len(t.unique),
        "nq": len(q.words),
        "qlen": len(a),
        "qnums": len(q.numbers),
        "tnums": len(t.numbers),
        "numextra": len(t.numbers - q.numbers),
        "nummiss": len(q.numbers - t.numbers),
        "numhit": len(q.numbers & t.numbers),
        "miss": len(q.unique - t.unique),
        "hit": len(q.unique & t.unique),
        "extra": len(t.unique - q.unique),
        "exact": bool(a) and a == b,
        "prefix": bool(a) and b.startswith(a),
        "t_in_q": bool(b) and b in a,
        "pos": b.find(a) if a else -1,
        "trans_in": bool(q.latin) and q.latin in t.latin,
        "first4": bool(a) and a[:4] == b[:4],
        "first_in": bool(q.words) and q.words[0] in t.unique,
        "last_in": bool(q.words) and q.words[-1] in t.unique,
        "titlefirst": bool(t.words) and t.words[0] in q.unique,
        "lenratio": len(a) / max(1, len(b)),
        "edit": fuzz.ratio(a, b) if a else 0,
        "ledit": fuzz.ratio(q.latin, t.latin) if q.latin else 0,
        "part": fuzz.partial_ratio(a, b) if a else 0,
        "sort": fuzz.token_sort_ratio(q.spaced, t.spaced) if a else 0,
        "set": fuzz.token_set_ratio(q.spaced, t.spaced),
        "start": fuzz.ratio(a, b[: len(a)]) if a else 0,
    }
    for key, left in q.parts.items():
        right = t.parts[key]
        hits = len(left & right)
        result[key + "_q"] = hits / max(1, len(left))
        result[key + "_t"] = hits / max(1, len(right))
        result[key + "_cos"] = hits / max(1, len(left) * len(right)) ** 0.5
    result.update(
        digits=sum(c.isdigit() for c in title),
        latins=sum("a" <= c <= "z" for c in title),
        hidden="скрыто" in title,
        new="нов" in title,
        orig="оригинал" in title,
        used="б/у" in title or " бу" in title,
        repair="ремонт" in title,
        slash=title.count("/"),
        comma=title.count(","),
        brackets=title.count("("),
        dash=title.count("-"),
    )
    return result


def batch_features(pairs):
    return np.asarray(
        [tuple(compare(q, t).values()) for q, t in pairs], dtype=np.float32
    )


def text_features(rows):
    pairs = rows.select("query", "title").unique(maintain_order=True)
    names = list(compare("", ""))
    batches = (part.rows() for part in pairs.iter_slices(10000))
    workers = min(6, os.cpu_count() or 1, (len(pairs) + 9999) // 10000)
    if workers <= 1:
        matrix = batch_features(pairs.rows())
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            matrix = np.concatenate(list(pool.map(batch_features, batches)))
    indices = (
        rows.select("query", "title")
        .join(
            pairs.with_row_index(),
            on=["query", "title"],
            how="left",
            maintain_order="left",
        )["index"]
        .to_numpy()
    )
    return dict(zip(names, matrix[indices].T, strict=True))
