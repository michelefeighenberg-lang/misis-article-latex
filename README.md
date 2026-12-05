# Прогнозирование движения пешеходов перед общественным рельсовым транспортом

Репозиторий исходного кода и LaTeX-рукописи статьи **«Сравнительное исследование эффективности нейросетевых моделей при прогнозировании движения пешеходов перед общественным рельсовым транспортом»** (НИТУ «МИСиС», кафедра инженерной кибернетики).

## Воспроизведение экспериментов и графиков

### Требования и окружение
- Python 3.10+ с пакетами `torch`, `numpy`, `opencv-python`, `ultralytics`, `matplotlib`, а также `tensorflow` / `tf_keras` (для предобученной ветви `PIEIntent`).
- Переменные окружения для внешних наборов данных и весов:
  - `TRAM_DATASET_DIR` — каталог корпуса `ge1.821` (`ge1/ge1.821.001.left.avi`…`030.left.avi`, `cam.ge1.821.csv`, `can.ge1.821.csv`, `gps.ge1.821.csv`); по умолчанию `../dataset`.
  - `PIE_DIR` — каталог репозитория [PIEPredict](https://github.com/aras62/PIEPredict) и аннотаций PIE (`../PIE/annotations`).
  - `PIE_ARTIFACTS_DIR` — каталог с кэшем разбора PIE (`pie_parsed_cache.pkl`), чекпоинтами моделей (`trained_models.pt`) и эталоном `tf_pretrained_results.json` (если веса отсутствуют, они обучаются на официальном разбиении PIE `set01/02/04` / `set05/06`).

### Порядок запуска конвейера
```bash
# 1. Калибровка плоской гомографии и оценка ошибки репроекции по RTK-GNSS
python3 scripts/calibrate_homography_ge1.py

# 2. Извлечение треков (YOLOv8n + ByteTrack), синхронизация CAN/RTK-GNSS и вероятностей намерения
python3 scripts/extract_ge1_dataset.py

# 3. Полный прогон 6 конфигураций, абляций и замеров задержек
python3 scripts/run_full_experiments.py

# 4. Генерация векторных рисунков figures/*.pdf
python3 scripts/generate_figures.py

# 5. Сквозная проверка арифметики и согласованности таблиц с JSON-артефактами
python3 scripts/verify_metrics.py
```

### Основные скрипты
- [`scripts/pie_models.py`](scripts/pie_models.py) — парсер PIE, архитектуры (`ClassicalLSTM`, `SocialSTGCNN`, `PIEPredictRail`), линейный фильтр Калмана (CV) и замеры задержек.
- [`scripts/calibrate_homography_ge1.py`](scripts/calibrate_homography_ge1.py) — калибровка гомографии $H$ по оптическому потоку, ширине колеи $1{,}524$~м и RTK-GNSS.
- [`scripts/extract_ge1_dataset.py`](scripts/extract_ge1_dataset.py) — детектирование, трекинг, интерполяция сетки $30$~Гц и визуальная оценка намерений `PIEIntent`.
- [`scripts/run_full_experiments.py`](scripts/run_full_experiments.py) — оценка моделей на PIE (`set03`) и `ge1.821`, расчет матрицы риска, $\overline{\Delta t}_{\text{lead}}$, абляции CAN против RTK-GNSS и контроль без интерполированных кадров.
- [`scripts/generate_figures.py`](scripts/generate_figures.py) — построение рисунков 1–3 в формате векторного PDF.
- [`scripts/verify_metrics.py`](scripts/verify_metrics.py) — автоматическая проверка сходимости таблиц в `article.tex` и `results/metrics_new_dataset.json`.

---

# Шаблон научной статьи НИТУ «МИСиС» (LaTeX)

LaTeX-шаблон статьи для сборника НИТУ «МИСиС»: XeLaTeX, две колонки.  
Репозиторий: [sadekovlar/misis-article-latex](https://github.com/sadekovlar/misis-article-latex)

Шаблон воспроизводит оформление эталонной статьи. **Параметры вёрстки заданы в `misisarticle.cls`** — в `.tex`-файле остаётся текст и команды титула.

## Быстрый старт

1. Откройте `article.tex`.
2. Компилятор: **XeLaTeX** (локально подойдёт и tectonic).
3. Заполните коды, название, авторов, аннотацию и ключевые слова.

### Overleaf

В Overleaf загружайте не весь репозиторий, а архив без примера:

```bash
make dist
# → dist/misis-article.zip
```

1. New Project → Upload Project → `dist/misis-article.zip`.
2. Menu → Compiler → **XeLaTeX**.
3. Главный файл — `article.tex`. Заполните блоки и нажмите Recompile.

### Локально

```bash
# macOS: MacTeX, либо brew install tectonic
make article
# PDF: build/article.pdf

# либо прямо:
tectonic article.tex
xelatex article.tex && xelatex article.tex
```

Файл `misisarticle.cls` должен лежать рядом с вашим `.tex`.

## Что заполнить в `article.tex`

1. `\grnti{}`, `\asjc{}`, `\oecd{}` — коды, либо `{}`, если код не нужен.
2. `\title{}` — название.
3. `\misisauthor{ФИО}{кафедра}{город, страна}{email}` — на каждого автора. Первый попадает в левую колонку, остальные — в правую.
4. `\abstract{}` или `\setabstract{}`, `\keywords{}` или `\setkeywords{}`. Пары команд эквивалентны.
5. Разделы `\section{}`, `\subsection{}`, рисунки, таблицы и список `\begin{thebibliography}`.

Список литературы набирается вручную в `thebibliography`. Класс оформляет этот список сам.

### Минимальный пример

```latex
\documentclass{misisarticle}

\grnti{47.01.07, 47.01.09}
\asjc{1707, 2207}
\oecd{1020, 1070}

\title{Название статьи}

\misisauthor{И.~О.~Иванов}{кафедра ... НИТУ «МИСиС»}{Москва, Россия}{student@edu.misis.ru}
\misisauthor{П.~П.~Петров}{кафедра ... НИТУ «МИСиС»}{Москва, Россия}{student2@edu.misis.ru}

\setabstract{Текст аннотации...}
\setkeywords{ключевое слово 1, ключевое слово 2}

\begin{document}
\maketitle

\section{Введение}
Текст раздела...
\end{document}
```

## Файлы

| Файл | Назначение |
|------|------------|
| `article.tex` | Пустой шаблон |
| `misisarticle.cls` | Класс оформления |
| `example/` | Эталонная статья для проверки класса, в zip для Overleaf не входит |
| `Makefile` | `make article`, `make example`, `make dist` |

## Оформление

| Элемент | Параметры |
|---------|-----------|
| Формат | A4, **две колонки** (IEEE-style) |
| Поля | верх 1,9 см; низ 2,54 см; лево/право 1,57 см; зазор колонок 0,635 см |
| Шрифт | Times New Roman, **10 pt** (в двухколоночном режиме). Если шрифта нет, класс берёт TeX Gyre Termes |
| Переносы слов | **отключены** по всему документу |
| Абзацный отступ | 0,51 см |
| Классификация | `ГРНТИ …`, `ASJC …`, `OECD …` — подпись и коды **в одной строке** |
| Название | 24 pt, по центру, на всю ширину; после него — строка отступа |
| Авторы | 11 pt; невидимая таблица: **1-й слева, 2-й справа**, между колонками пустой зазор; внутри каждой ячейки текст **по центру** |
| Аннотация | **Аннотация —** текст (метка и текст **жирным**, в колонках) |
| Ключевые слова | **Ключевые слова —** текст (жирным) |
| Раздел | **I. ВВЕДЕНИЕ** — римские цифры, small caps, по центру |
| Подраздел | *A. LISA* — буквы A, B, C…, курсив |
| Подписи рисунков | «Рис. N.», мелкий шрифт |
| Подписи таблиц | «Таблица I.» (римские цифры) |
| Литература | заголовок **ЛИТЕРАТУРА** по центру; `[N]` и текст на одной строке, мелкий шрифт |

## Пример

Каталог `example/` — полная статья, по которой сверяется класс. Это не заготовка для новой работы.

```bash
make example
# готовый PDF для просмотра: example/build/example.pdf
```

Рядом с `example.tex` лежит ссылка `misisarticle.cls` на класс в корне, поэтому команда `\documentclass` такая же, как в шаблоне. PDF шаблона и примера можно скачать из артефактов [GitHub Actions](https://github.com/sadekovlar/misis-article-latex/actions): `article.pdf` и `example.pdf`.

## Чек-лист перед сдачей

- [ ] Компилятор: **XeLaTeX** (или tectonic)
- [ ] Файл `misisarticle.cls` рядом с вашим `.tex`
- [ ] Заполнены коды, аннотация и ключевые слова
- [ ] Рисунки с подписями «Рис. N.»
- [ ] Таблицы с подписями «Таблица …»
- [ ] PDF собирается без ошибок

## Лицензия

Класс `misisarticle.cls` распространяется под [LPPL 1.3c](https://www.latex-project.org/lppl/). Текст лицензии — в файле `LICENSE`.
