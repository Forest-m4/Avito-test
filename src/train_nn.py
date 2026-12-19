import argparse
from pathlib import Path

import polars as pl

from history import history_features
from train_lgb import KEYS, model_features, read_rows, training_data, write_submission


def load_data(folder, day):
    rows, history = training_data(folder / "train.csv.gz", actions=True)
    if day is not None:
        rows = rows.filter(pl.col("day") <= day)
        mask = rows["day"] < day
        if not mask.any() or mask.all():
            raise ValueError(f"Недостаточно данных для проверки на дне {day}")

    x = model_features(rows, folder).hstack(history_features(rows, history))
    if day is not None:
        return rows.filter(mask), x.filter(mask), rows.filter(~mask), x.filter(~mask)

    test = read_rows(folder / "test.csv.gz").sort(KEYS)
    test_x = model_features(test, folder).hstack(history_features(test, history))
    return rows, x, test, test_x


def main():
    parser = argparse.ArgumentParser(prog="python src/train_nn.py")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--finetune", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--day", type=int, default=4)
    mode.add_argument("--predict", type=Path, metavar="CSV")
    args = parser.parse_args()
    day = None if args.predict else args.day
    rows, x, other, other_x = load_data(args.data, day)

    import torch

    from nn_data import prepare
    from ranker import rank

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, candidate = prepare(rows, x, other, other_x, device)
    del x, other_x
    if args.finetune:
        from finetune import finetune

        scores, _ = finetune(train, candidate, rows, other, args.data)
    else:
        scores = rank(train, candidate)
    if args.predict:
        write_submission(other, scores, args.data, args.predict)
    else:
        ndcg = candidate.groups.score(scores)
        print(f"day {day}, searches {len(ndcg)}, NDCG@10 {ndcg.mean():.8f}")


if __name__ == "__main__":
    main()
