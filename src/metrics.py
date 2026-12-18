"""NDCG@10 с линейными весами действий 0, 1 и 3."""

import numpy as np


def starts(groups):
    """Индексы первых строк последовательных выдач."""
    return np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]


class Eval:
    """Строки должны быть упорядочены по search_id, затем по item_id."""

    def __init__(self, g, y):
        if len(y) == 0 or len(g) != len(y):
            raise ValueError("Нужны непустые группы и метки одинаковой длины")
        self.st = starts(g)
        self.n = np.diff(np.r_[self.st, len(y)])
        self.g = np.repeat(np.arange(len(self.st)), self.n)
        self.y = np.asarray(y, dtype=float)
        position = np.arange(len(y)) - self.st[self.g]
        self.discount = np.where(position < 10, 1 / np.log2(position + 2), 0.0)
        self.idcg = self.dcg(self.y)
        self.ok = self.idcg > 0

    def dcg(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.y.shape or not np.isfinite(scores).all():
            raise ValueError("Для каждой строки нужен один конечный скор")
        # Стабильная сортировка сохраняет порядок item_id при одинаковом скоре.
        order = np.lexsort((-scores, self.g))
        return np.add.reduceat(self.y[order] * self.discount, self.st)

    def score(self, scores):
        return self.dcg(scores)[self.ok] / self.idcg[self.ok]

    def report(self, scores):
        if not self.ok.any():
            raise ValueError("В выбранных выдачах нет положительных действий")
        return round(float(self.score(scores).mean()), 6)
