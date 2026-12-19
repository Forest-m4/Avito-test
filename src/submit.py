import argparse
from pathlib import Path

from train_lgb import tree_scores, write_submission
from train_nn import load_data


def blend(trees, neural, joint, text, age):
    return 0.25 * trees + 0.50 * neural + 0.25 * joint + 0.16 * text - 0.015 * age


def run(folder, day, output):
    print("Подготовка признаков", flush=True)
    rows, x, other, other_x = load_data(folder, day)

    import torch

    from finetune import finetune
    from nn_data import prepare
    from ranker import rank

    print("LightGBM", flush=True)
    trees = tree_scores(rows, x, other_x)
    age = other_x["age_delta"].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, candidate = prepare(rows, x, other, other_x, device)
    del x, other_x
    print("Нейросеть", flush=True)
    neural = rank(train, candidate)
    print("Дообучение MiniLM", flush=True)
    joint, text = finetune(train, candidate, rows, other, folder)
    scores = blend(trees, neural, joint, text, age)
    if day is not None:
        ndcg = candidate.groups.score(scores)
        print(f"day {day}, searches {len(ndcg)}, NDCG@10 {ndcg.mean():.8f}")
    else:
        write_submission(other, scores, folder, output / "submission.csv")


def main():
    parser = argparse.ArgumentParser(prog="python src/submit.py")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--day", type=int, help="День для проверки вместо прогноза на тесте"
    )
    args = parser.parse_args()
    run(args.data, args.day, args.output)


if __name__ == "__main__":
    main()
