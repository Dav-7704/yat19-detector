# Поиск печатей и подписей в YAT‑19

Детектор на Python и Ultralytics YOLO11n получает скан архивной страницы и возвращает координаты рамок для печатей (`stamp`) и подписей (`signature`).

Использован один ZIP на 5 000 страниц из [YAT‑19](https://huggingface.co/datasets/konstantinkozhin/YAT-19), вариант `images 1440/images 0.zip`. Авторская разметка YAT‑19 относится к текстовым строкам. Для детектора использована отдельная визуальная разметка из `annotations/`.

## Рабочая версия

После расширения разметки YOLO11n дообучен на 79 сканах с 182 подписями и 45 печатями и штампами. Для выбора весов и порогов использованы 16 страниц валидации. Рабочий запуск ищет подписи с `YAT19_round3.pt` и печати с `YAT19_best.pt`. На 24 страницах основного теста число верных рамок подписей выросло с 6 до 11 из 59, а число ложных рамок подписей сократилось с 12 до 9.

### Запуск в Windows

**[Скачать готовый ZIP для Windows](https://github.com/Dav-7704/yat19-detector/releases/download/v0.3.0/yat19-detector-round3-windows.zip).** В архиве есть оба файла весов, код запуска и три проверочных скана. Распакуйте архив и выполните [установку зависимостей](#установка) из распакованной папки.

Если вы скачали исходный код отдельно, скопируйте из архива оба файла `.pt` в папку с `run-improved.cmd`. Добавьте JPG или PNG в `test_pages`. SHA-256 весов указан в [контрольных суммах](results/round3_weights.sha256).

Щёлкните дважды по `run-improved.cmd` или выполните команду в папке с этим файлом:

```powershell
.\run-improved.cmd 1
```

Режим `1` использует порог 0,034 для подписей, режим `2` — 0,004 и предлагает больше кандидатов. Порог для печатей в обоих режимах равен 0,052. В Проводнике можно перетащить отдельный скан или папку со сканами на `run-improved.cmd`. В `runs/<имя запуска>/annotated` сохраняются изображения с рамками. В `pages.csv` записано число предсказаний на страницу, а в `detections.csv` — координаты и балл каждой рамки.

### Дообучение

После [подготовки исходных данных](#подготовка-данных) соберите расширенную выборку. `annotations/train_extra_round2.json` объединяет прежнюю дополнительную разметку и 24 новых страницы.

```bash
python prepare_data.py yolo --work data --label-dir annotations --extra-train annotations/train_extra_round2.json --output data/yolo-round3
python train.py --config configs/round3-fullpage.yaml --data data/yolo-round3/data.yaml --weights YAT19_best.pt --project runs/round3 --name fullpage
```

В рабочей версии использована контрольная точка `fullpage/epoch6.pt` из этого прогона, сохранённая как `YAT19_round3.pt`. Разметка дополнительного теста из 12 страниц доступна в [annotations/test_holdout_round3.json](annotations/test_holdout_round3.json).

### Результаты рабочей версии

Совпадение засчитывается при правильном классе и IoU от 0,50. В таблице доли показывают число верных рамок из числа объектов в разметке.

| Тест | Версия и режим | Подписи | Ложные рамки подписей | Печати | Ложные рамки печатей |
|---|---|---:|---:|---:|---:|
| Основной, 24 страницы | Исходная | 6/59 | 12 | 6/6 | 8 |
| Основной, 24 страницы | Рабочая, режим 1 | 11/59 | 9 | 6/6 | 8 |
| Основной, 24 страницы | Рабочая, режим 2 | 18/59 | 57 | 6/6 | 8 |
| Дополнительный, 12 страниц | Исходная | 1/48 | 8 | 5/9 | 3 |
| Дополнительный, 12 страниц | Рабочая, режим 1 | 3/48 | 8 | 5/9 | 3 |
| Дополнительный, 12 страниц | Рабочая, режим 2 | 11/48 | 35 | 5/9 | 3 |

Подробные показатели по обоим классам собраны в [results/round3_metrics.csv](results/round3_metrics.csv). Рабочая версия помогает искать кандидатов для ручной проверки. На основном тесте в режиме 1 она пропустила 48 из 59 подписей.

## Установка

Нужен Python 3.12. Команды ниже рассчитаны на терминал в корне репозитория.

В Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

В Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Эти команды устанавливают сборку PyTorch для CPU. На компьютере с совместимой видеокартой можно установить подходящую сборку PyTorch и передать `--device 0`.

## Подготовка данных

Скачайте [архив изображений](https://huggingface.co/datasets/konstantinkozhin/YAT-19/resolve/df85fc973923d82ee7fcddb76cccb6694a9c8a7a/images%201440/images%200.zip) и [metadata.csv](https://huggingface.co/datasets/konstantinkozhin/YAT-19/resolve/df85fc973923d82ee7fcddb76cccb6694a9c8a7a/metadata.csv) в папку `data`, назовите архив `yat19-1440-0.zip`.

SHA-256 архива — `78462225f8fbcd2ebd367c70f7fca519cb57260c9a16e2c92119af1c62dc994c`. Для архива и распакованных страниц понадобится около 5 ГБ диска.

```bash
python prepare_data.py extract --archive data/yat19-1440-0.zip --metadata data/metadata.csv --work data
python prepare_data.py yolo --work data --label-dir annotations --output data/yolo
```

Первый скрипт собирает список страниц и назначает группы по архивным делам. Второй строит набор YOLO только из страниц с визуальной разметкой. Пустой список рамок означает, что на просмотренной странице не отмечено целевых объектов. В JSON рамка хранится как `[class_id, x1, y1, x2, y2]` с координатами от 0 до 1. Класс 0 обозначает оттиск печати, штамп или видимую фискальную печать. Класс 1 обозначает различимую рукописную подпись. Печатные гербы на бланках, обычный текст и сомнительные росчерки в классы не включались.

## Обучение и оценка исходной версии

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

## Пакетный запуск исходной версии

```bash
python detect.py --weights runs/fine/weights/best.pt --work data --output runs/archive --imgsz 768 --conf 0.052
python detect.py --weights runs/fine/weights/best.pt --source path/to/new-page.jpg --output runs/new --imgsz 768 --conf 0.052
```

Для запуска с готовыми весами подставьте путь к файлу `YAT19_best.pt` в параметр `--weights`. В командах можно использовать порог, подобранный на валидации. `pages.csv` содержит строку на каждую обработанную страницу, в том числе с нулевым числом объектов. В `detections.csv` для каждой найденной рамки указаны класс, нормированные координаты и уверенность модели.

## Результаты исходной версии

В исходном прогоне использован запуск `fine` с входным размером 768 и порогом уверенности `0.052`. На 24 отдельно размеченных страницах получены следующие показатели.

| Класс | Размечено | Верные рамки | Лишние рамки | Пропуски | Точность | Полнота | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Печать | 6 | 6 | 8 | 0 | 42,9 % | 100,0 % | 83,4 % |
| Подпись | 59 | 6 | 12 | 53 | 33,3 % | 10,2 % | 13,1 % |

Исходной версией обработаны все 5 000 страниц. Сохранены предсказания 2433 печатей и 1938 подписей. Точность таблицы проверена на тестовой выборке.

В `results/` лежат метрики, логи трёх обучений и примеры предсказаний на тестовых страницах в JSON и CSV. Скрипт оценки сохраняет иллюстрации для локального просмотра.

Контрольная сумма исходных весов `YAT19_best.pt` находится в `results/weights.sha256`.

## Источники

- Исходные сканы и метаданные — [YAT‑19](https://huggingface.co/datasets/konstantinkozhin/YAT-19).
- Начальные веса — [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
- Для эксперимента с предразметкой проверены [DocLayout-YOLO на архивных документах](https://huggingface.co/Hukyl/kgb-archive-doclayout-yolov10m) и [docuVisio](https://huggingface.co/neyli/docuVisio). Их исходные предсказания используются для поиска страниц для просмотра. Метки обучения внесены после визуального просмотра.

Исторический детектор для сравнения можно запустить с отдельной зависимостью `doclayout-yolo==0.0.4`, указав путь к его весам и `--backend doclayout --threshold 0.25` в команде оценки. Для обучения YOLO11n и полного прогона достаточно основных зависимостей.
