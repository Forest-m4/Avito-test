# Ранжирование объявлений в поиске

Запуск проверен на Python 3.12 с поддержкой CUDA в PyTorch. При первом запуске модели E5 и MiniLM загружаются с Hugging Face.

В корне проекта создайте папку `data/` и положите в неё `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py` из [набора данных](https://disk.yandex.ru/d/j5Z5loitHyjUjg). Установите зависимости и запустите обучение из корня проекта.

```bash
python -m pip install -r requirements.txt
python src/submit.py
```

Скрипт сохранит прогнозы в `outputs/submission.csv` и упакует их в `outputs/submission-top10.txt`. Содержимое TXT вставьте в поле ответа на Stepik.

Команда `python src/submit.py --day 4` обучает модели на данных за дни 0–3 и считает NDCG@10 за день 4 без выгрузки файлов.
