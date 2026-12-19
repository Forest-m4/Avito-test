import argparse
import subprocess
import sys
from pathlib import Path


def blend(trees, neural, joint, text, age):
    return 0.25 * trees + 0.50 * neural + 0.25 * joint + 0.16 * text - 0.015 * age


def pack(folder, output):
    subprocess.run(
        [
            sys.executable,
            folder / "pack_submission.py",
            output / "submission.csv",
            "--candidates",
            folder / "test.csv.gz",
            "--output",
            output / "submission-top10.txt",
        ],
        check=True,
    )


def run(folder, day, output):
    from train_lgb import tree_scores, write_submission
    from train_nn import load_data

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
        pack(folder, output)


def main():
    parser = argparse.ArgumentParser(
        prog="python src/submit.py",
        description="Обучение моделей и подготовка ответа для Stepik",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Запуск из корня проекта с Python 3.12\n"
            "1. Поместите train.csv.gz, test.csv.gz, sample_submission.csv и "
            "pack_submission.py из задания в data/.\n"
            "2. Установите зависимости командой python -m pip install -r requirements.txt\n"
            "3. Выполните python src/submit.py\n"
            "Для обучения рекомендуется видеокарта с CUDA. При первом запуске "
            "модели загрузятся с Hugging Face.\n"
            "В поле ответа вставьте содержимое outputs/submission-top10.txt."
        ),
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="Каталог с данными"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs"), help="Каталог для CSV и TXT"
    )
    parser.add_argument(
        "--day", type=int, help="День для проверки вместо прогноза на тесте"
    )
    args = parser.parse_args()
    files = ["train.csv.gz"]
    if args.day is None:
        files.extend(["test.csv.gz", "sample_submission.csv", "pack_submission.py"])
        for name in ("submission.csv", "submission-top10.txt"):
            if (args.output / name).exists():
                parser.error(
                    f"{args.output / name} уже существует. Выберите другой --output"
                )
    for name in files:
        if not (args.data / name).is_file():
            parser.error(f"Нет файла {args.data / name}")
    run(args.data, args.day, args.output)


if __name__ == "__main__":
    main()
