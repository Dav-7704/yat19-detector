# Поиск печатей и подписей в YAT‑19

Детектор на Python и Ultralytics YOLO11n получает скан архивной страницы и возвращает координаты рамок для печатей (`stamp`) и подписей (`signature`).

Использован один ZIP на 5 000 страниц из [YAT‑19](https://huggingface.co/datasets/konstantinkozhin/YAT-19), вариант `images 1440/images 0.zip`. Авторская разметка YAT‑19 относится к текстовым строкам. Для детектора использована отдельная визуальная разметка из `annotations/`.

## Установка

Нужен Python 3.12. Команды ниже рассчитаны на терминал в корне репозитория.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Команды запускают вычисления на CPU. На компьютере с совместимой видеокартой можно установить подходящую сборку PyTorch и передать `--device 0`.

## Подготовка данных

Скачайте [архив изображений](https://huggingface.co/datasets/konstantinkozhin/YAT-19/resolve/df85fc973923d82ee7fcddb76cccb6694a9c8a7a/images%201440/images%200.zip) и [metadata.csv](https://huggingface.co/datasets/konstantinkozhin/YAT-19/resolve/df85fc973923d82ee7fcddb76cccb6694a9c8a7a/metadata.csv) в папку `data`, назовите архив `yat19-1440-0.zip`.

SHA-256 архива — `78462225f8fbcd2ebd367c70f7fca519cb57260c9a16e2c92119af1c62dc994c`. Для архива и распакованных страниц понадобится около 5 ГБ диска.

```bash
python prepare_data.py extract --archive data/yat19-1440-0.zip --metadata data/metadata.csv --work data
python prepare_data.py yolo --work data --label-dir annotations --output data/yolo
```

Первый скрипт собирает список страниц и назначает группы по архивным делам. Второй строит набор YOLO только из страниц с визуальной разметкой. Пустой список рамок означает, что на просмотренной странице не отмечено целевых объектов. В JSON рамка хранится как `[class_id, x1, y1, x2, y2]` с координатами от 0 до 1. Класс 0 обозначает оттиск печати, штамп или видимую фискальную печать. Класс 1 обозначает различимую рукописную подпись. Печатные гербы на бланках, обычный текст и сомнительные росчерки в классы не включались.

## Обучение и оценка

```bash
python train.py --config configs/pilot.yaml --data data/yolo/data.yaml --project runs --name visual-pilot --stop-after 9
python prepare_data.py yolo --work data --label-dir annotations --extra-train annotations/train_extra.json --output data/yolo-expanded
python train.py --config configs/expanded.yaml --data data/yolo-expanded/data.yaml --project runs --name expanded --threads 4
python train.py --config configs/fine.yaml --data data/yolo-expanded/data.yaml --weights runs/expanded/weights/best.pt --project runs --name fine --threads 4
python evaluate.py --weights runs/fine/weights/best.pt --truth annotations/val.json --pages data/pages --output runs/validation --imgsz 768 --calibrate
python evaluate.py --weights runs/fine/weights/best.pt --truth annotations/test.json --pages data/pages --output runs/test --imgsz 768 --threshold 0.052
```

Для расширенного эксперимента использованы 55 обучающих страниц, для базового — 28. Третий запуск продолжает обучение расширенной версии с входом 768 пикселей. В базовом запуске сохранены веса первых девяти эпох, с расписанием настроек на 24 эпохи. Наборы для проверки совпадают.

В последней команде подставьте значение `threshold` из `runs/validation/metrics.json`. Оно выбирается по F₂ на валидационной выборке с большим весом пропусков. Совпадением считается правильный класс и IoU не ниже 0,50. Для AP учитывается ранжирование по уверенности детектора. Тестовые страницы происходят из архивных дел, исключённых из обучения и валидации.

## Запуск на всех страницах или новом документе

```bash
python detect.py --weights runs/fine/weights/best.pt --work data --output runs/archive --imgsz 768 --conf 0.052
python detect.py --weights runs/fine/weights/best.pt --source path/to/new-page.jpg --output runs/new --imgsz 768 --conf 0.052
```

Для запуска с готовыми весами подставьте путь к файлу `YAT19_best.pt` в параметр `--weights`. В командах можно использовать порог, подобранный на валидации. `pages.csv` содержит строку на каждую обработанную страницу, в том числе с нулевым числом объектов. В `detections.csv` для каждой найденной рамки указаны класс, нормированные координаты и уверенность модели.

## Результаты

В итоговом прогоне использован запуск `fine` с входным размером 768 и порогом уверенности `0.052`. На 24 отдельно размеченных страницах получены следующие показатели.

| Класс | Размечено | Верные рамки | Лишние рамки | Пропуски | Точность | Полнота | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Печать | 6 | 6 | 8 | 0 | 42,9 % | 100,0 % | 83,4 % |
| Подпись | 59 | 6 | 12 | 53 | 33,3 % | 10,2 % | 13,1 % |

Обработаны все 5 000 страниц. Сохранены предсказания 2433 печатей и 1938 подписей. Точность таблицы проверена на тестовой выборке.

В `results/` лежат метрики, логи трёх обучений и примеры предсказаний на тестовых страницах в JSON и CSV. Скрипт оценки сохраняет иллюстрации для локального просмотра.

Готовые веса предоставляются отдельно как `YAT19_best.pt`. Контрольная сумма находится в `results/weights.sha256`. При публикации на GitHub веса можно добавить в релиз.

## Источники

- Исходные сканы и метаданные — [YAT‑19](https://huggingface.co/datasets/konstantinkozhin/YAT-19).
- Начальные веса — [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
- Для эксперимента с предразметкой проверены [DocLayout-YOLO на архивных документах](https://huggingface.co/Hukyl/kgb-archive-doclayout-yolov10m) и [docuVisio](https://huggingface.co/neyli/docuVisio). Их исходные предсказания используются для поиска страниц для просмотра. Метки обучения внесены после визуального просмотра.

Исторический детектор для сравнения можно запустить с отдельной зависимостью `doclayout-yolo==0.0.4`, указав путь к его весам и `--backend doclayout --threshold 0.25` в команде оценки. Для обучения YOLO11n и полного прогона достаточно основных зависимостей.
