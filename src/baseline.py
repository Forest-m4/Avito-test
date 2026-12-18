"""Сортировка по pctr на одном дне из train.

Из корня проекта (Python 3.12)
    python -m pip install -r requirements.txt
    python src/baseline.py --train data/train.csv.gz --day 4
"""

import argparse
from pathlib import Path

import polars as pl

from metrics import Eval


def evaluate(path: Path, day: int) -> tuple[int, float]:
    rows = (
        pl.scan_csv(path, schema_overrides={"search_id": pl.String, "item_id": pl.String})
        .filter(pl.col("day") == day)
        .select("search_id", "item_id", "pctr", "target")
        .sort("search_id", "item_id")
        .collect()
    )
    if rows.is_empty():
        raise ValueError(f"В train нет строк для дня {day}")
    metric = Eval(rows["search_id"].rle_id().to_numpy(), rows["target"].to_numpy())
    values = metric.score(rows["pctr"].to_numpy())
    if not len(values):
        raise ValueError(f"В день {day} нет выдач с действиями")
    return len(values), float(values.mean())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--day", type=int, default=4)
    args = parser.parse_args()
    count, score = evaluate(args.train, args.day)
    print(f"День {args.day} | Выдач с действиями {count} | NDCG@10 = {score:.8f}")


if __name__ == "__main__":
    main()
