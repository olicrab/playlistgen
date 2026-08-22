# playlistgen

Локальный CLI для macOS: сканирует папку с аудио, считает эмбеддинги CLAP, по текстовому промпту на русском подбирает треки и создаёт плейлист в Apple Music (Music.app).

Воспроизведение аудио не входит в эту версию — только индексация, поиск и экспорт плейлиста. Ничего не уходит в облако, кроме первой загрузки весов модели с Hugging Face.

## Требования

- macOS (Apple Silicon предпочтителен)
- Python 3.11+
- [ffmpeg](https://ffmpeg.org/) для M4A/ALAC/AAC: `brew install ffmpeg`
- Music.app с локальными файлами в медиатеке (стриминговые треки без файла не поддерживаются)

## Установка

Из папки приложения:

```bash
cd playlistgen
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Для разработки:

```bash
pip install -e ".[dev]"
pytest
```

Первый запуск команды `index` скачает веса CLAP (`laion/larger_clap_general` по умолчанию) в `data/models`.

Не используйте `laion/larger_clap_music`: в Hugging Face Transformers у этой модели сломан текстовый энкодер, все промпты схлопываются в один вектор и подборка становится случайной. Более тяжёлая **рабочая** модель — `laion/larger_clap_general`; более быстрая — `laion/clap-htsat-unfused`. После смены `clap_model` обязательно переиндексируйте библиотеку.

## Конфигурация

Пример: [`example.config.toml`](example.config.toml).

Поиск файла настроек:

1. флаг `--config`
2. `./config/config.toml` относительно текущей директории
3. `~/.playlistgen/config.toml`

В этой рабочей области готовый файл лежит в `../config/config.toml`. Данные (SQLite, FAISS, кэш модели) пишутся в `../data`.

## Использование

Команды CLI на английском. Русские имена команд остаются скрытыми синонимами.

```bash
# Set the music folder
playlistgen library ~/Music/Music

# Build / update the index (safe to interrupt — it resumes)
playlistgen index

# Recompute everything
playlistgen index --force

# Free-text prompt
playlistgen generate "грустный вечер у окна" --count 30

# Named preset
playlistgen presets
playlistgen preset rock --count 40 --name "Рок на вечер"

# Preview only, do not create a Music.app playlist
playlistgen generate "фокус для работы" --no-export

# Status
playlistgen status

# Desktop GUI
pip install -e ".[gui]"
playlistgen gui
```

Default playlist size is 30. If `--name` is omitted, the playlist title is derived from the prompt or preset plus the current time.

## Graphical interface

`playlistgen gui` opens a desktop window (CustomTkinter) built around the same use-cases as the CLI. Features come from common playlist tools (PlaylistAI, TuneMyMusic, Apple Music Smart Playlists / Playlist Playground, beets smart playlists):

- Choose the local library folder and see index status
- Incremental index with a progress bar (optional full recompute)
- Free-text prompt plus mood preset chips
- Track count, playlist name, optional hard BPM range
- Preview ranked tracks (score, BPM) before exporting
- Uncheck tracks, then export the rest to Music.app
- Prompt history and “Show in Finder”

There is still no in-app audio player — preview, then listen in Music.app.

## Пресеты

| Команда | Название |
|---|---|
| `рок` | Рок |
| `грустно` | Грустно / Меланхолия |
| `весело` | Весело / Позитив |
| `рэп` | Рэп / Хип-хоп |
| `чилл` | Чилл / Эмбиент |
| `энергично` | Энергично / Тренировка |
| `фокус` | Фокус / Концентрация |
| `вечеринка` | Вечеринка |
| `джаз` | Джаз |
| `инди` | Инди |

## Экспорт в Apple Music

При первом запуске macOS спросит разрешение на управление Music.app. Если его нет:

**Системные настройки → Конфиденциальность и безопасность → Автоматизация** — разрешите Terminal / iTerm / Python управлять Music.

Файлы, которых ещё нет в медиатеке, AppleScript попытается добавить. Плейлист появляется в Music.app сразу и дальше синхронизируется как обычный пользовательский плейлист.

## Архитектура

Слои Clean Architecture: Domain → Application → Infrastructure → Interface (CLI). Порты: `AudioEmbedder`, `FeatureExtractor`, `VectorStore`, `MetadataStore`, `PlaylistExporter`. Подробности: [`../docs/architecture.md`](../docs/architecture.md).

Кэш версионируется как `имя_модели:версия_фич`. Меняется модель — при следующем `index` пересчитываются только несовместимые записи. Неизменённые файлы (тот же путь + mtime + размер) пропускаются.

## Устройство данных

```
data/
  db/metadata.sqlite     # метаданные, эмбеддинги, MIR-фичи
  vectors/vectors.faiss  # FAISS IndexFlatIP
  vectors/ids.json
  models/                # Hugging Face cache
```
