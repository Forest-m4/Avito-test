import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from features import features
from history import add_history, prepare_history
from metrics import Eval

KEYS = ["search_id", "item_id"]
CONFIGS = {
    "binary": (12, 15, 210, 0.065, 1.4),
    "softmax": (324, 15, 210, 0.08, 1.7),
    "small": (14, 8, 270, 0.08, 1.3),
}


def read_rows(path):
    rows = pl.read_csv(path, schema_overrides=dict.fromkeys(KEYS, pl.String))
    return rows.with_columns(
        pl.col("query", "title")
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е")
    )


def training_data(path, actions=False):
    rows = read_rows(path)
    active = rows.filter(pl.col("target").max().over("search_id") > 0)
    return active.sort(KEYS), prepare_history(rows, actions)


def metric(rows):
    return Eval(rows["search_id"].rle_id().to_numpy(), rows["target"].to_numpy())


def query_softmax(groups, weights):
    target = groups.y * weights
    total = np.add.reduceat(target, groups.st)[groups.g]

    def objective(scores, _):
        if np.max(np.abs(scores)) > 500:
            scores = scores - np.maximum.reduceat(scores, groups.st)[groups.g]
        exp = np.exp(scores)
        prob = exp / np.add.reduceat(exp, groups.st)[groups.g]
        grad = total * prob - target
        hess = prob * (1 - prob) * total
        return grad, hess

    return objective


def model_features(rows, model_dir=None):
    x = features(rows)
    if model_dir is not None:
        from embeddings import semantic_features

        x = x.hstack(semantic_features(rows, model_dir, x))
    return x


def fit(rows, x, loss):
    seed, leaves, rounds, rate, scale = CONFIGS[loss]
    groups = metric(rows)
    recent = rows["day"].to_numpy() >= 3
    weights = np.where(recent, scale, 1.0) / groups.idcg[groups.g]
    if loss != "binary":
        objective = query_softmax(groups, weights)
        sample_weight = None
    else:
        objective = "binary"
        sample_weight = weights * np.where(groups.y == 3, 3.0, 1.0)

    data = lgb.Dataset(
        x.to_numpy(), label=groups.y > 0, weight=sample_weight, feature_name=x.columns
    )
    params = {
        "objective": objective,
        "learning_rate": rate,
        "num_leaves": leaves,
        "min_data_in_leaf": 280,
        "min_sum_hessian_in_leaf": 9,
        "lambda_l2": 5,
        "feature_fraction": 0.73,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "max_bin": 80,
        "num_threads": 9,
        "force_col_wise": True,
        "seed": seed,
        "verbosity": -1,
    }
    return lgb.train(params, data, num_boost_round=rounds)


def predict(model, x):
    x = x.select(model.feature_name())
    return model.predict(x.to_numpy(), raw_score=True, num_threads=9)


def tree_scores(rows, x, other_x):
    scores = np.zeros(len(other_x))
    for name, weight in (("binary", 0.33), ("softmax", 0.44), ("small", 0.23)):
        model = fit(rows, x, name)
        scores += weight * predict(model, other_x)
    return scores


def validate(rows, day, loss, model_dir=None):
    rows = rows.filter(pl.col("day") <= day)
    train = rows.filter(pl.col("day") < day)
    valid = rows.filter(pl.col("day") == day)
    if train.is_empty() or valid.is_empty():
        raise ValueError(f"Недостаточно данных для проверки на дне {day}")
    x = model_features(rows, model_dir)
    model = fit(train, x.filter(rows["day"] < day), loss)
    scores = predict(model, x.filter(rows["day"] == day))
    evaluation = metric(valid)
    base = evaluation.score(valid["pctr"].to_numpy())
    result = evaluation.score(scores)
    print(f"day {day}, searches {len(result)}")
    print(f"pctr {base.mean():.8f}, lightgbm ({loss}) {result.mean():.8f}")
    return result - base


def export(train, history, folder, output, loss, model_dir=None):
    model = fit(train, model_features(train, model_dir), loss)
    test = read_rows(folder / "test.csv.gz").sort(KEYS)
    test = add_history(test, history)
    scores = predict(model, model_features(test, model_dir))
    write_submission(test, scores, folder, output)


def write_submission(test, scores, folder, output):
    sample = pl.read_csv(
        folder / "sample_submission.csv",
        columns=KEYS,
        schema_overrides=dict.fromkeys(KEYS, pl.String),
    )
    ranked = test.select(KEYS).with_columns(pl.Series("score", scores))
    answer = sample.join(
        ranked, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if len(answer) != len(test) or not np.isfinite(answer["score"].to_numpy()).all():
        raise ValueError("Проверь пары в шаблоне и прогнозы")
    output.parent.mkdir(parents=True, exist_ok=True)
    answer.write_csv(output)
    print(f"{output} ({len(answer)} rows)")


def main():
    parser = argparse.ArgumentParser(prog="python src/train_lgb.py")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--past-actions", action="store_true")
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--loss", choices=CONFIGS, default="softmax")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--day", type=int, default=4)
    mode.add_argument("--predict", type=Path, metavar="CSV")
    args = parser.parse_args()
    rows, history = training_data(args.data / "train.csv.gz", args.past_actions)
    train = add_history(rows, history)
    model_dir = args.data if args.embeddings else None
    if args.predict:
        export(train, history, args.data, args.predict, args.loss, model_dir)
    else:
        validate(train, args.day, args.loss, model_dir)


if __name__ == "__main__":
    main()
