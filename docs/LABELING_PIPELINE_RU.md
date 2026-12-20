# Экспериментальный пайплайн разметки

Отдельный прототип, не предназначенный для сдачи в неизменном виде: правила DSSC5113 запрещают coding agents и требуют собственную ручную тестовую разметку. Обучающие метки — черновики, не главным образом независимая разметка. Test не отправляется в API и отключён в новых экспериментальных снимках.

## Установка обновления

Распакуйте ZIP с заменой файлов из корня существующего final-dl. Архив содержит только изменения, не содержит датасетов, моделей и метрик. Предварительно сохраните свои изменения. Команды выполнять из корня, с host Python 3 и PyYAML (venv либо установленный пакет). API клиент использует стандартную библиотеку Python. В вашем окружении GPU Docker уже настроен. Перезапустите monitoring, чтобы подхватить новые mounts:

    mkdir -p labeling
    docker compose up -d --force-recreate metrics prometheus grafana

## 1. Подготовить черновик

Вход: только data/raw/train/*.jsonl. data/processed не требуется. Пайплайн нормализует, предварительно редактирует очевидные персональные номера, фильтрует длину и рейтинги, удаляет точные и близкие дубликаты (Jaccard 5-грамм >= 0.8), перемешивает группы с seed 42, сохраняет кандидатов без меток и хеши исходных файлов в labeling/ID. По запросу пользователя включены все источники и рейтинги: RAW_INCLUDE_HF=true и RAW_INCLUDE_POSITIVE=true. Это настройки, а не независимое подтверждение юридических разрешений. При необходимости исключить источники используйте --no-include-hf или --no-include-positive. Отзывы, не соответствующие задаче, учитель предлагает отклонить. --limit ограничивает отобранные записи, а не сырой файл. API маркирует неподходящие к задаче жалобы как relevant=false и предлагает reject; вы можете исправить это при просмотре. Regex остаётся исключительно smoke. Test candidates не читаются и не маркируются.

Сначала один раз создайте локальный конфиг:

    python3 -m scripts.env_config
    nano .env

Укажите LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (если нужен), LLM_WORKERS, остальные настройки. Не используйте подстановки shell внутри .env; значения буквальные. Экспортированные переменные окружения имеют приоритет, а CLI опции переопределяют defaults. Для доступа к API требуется --allow-api-upload или LLM_ALLOW_API_UPLOAD=true после проверки приватности.

    python3 -m scripts.label_pipeline prepare --id llm-001 --mode llm --allow-api-upload

Ключ LLM_API_KEY только в локальном .env. Не добавляйте его в Git/README/архив. Установщик добавляет правила игнорирования и не перезаписывает существующий .env. Batch size / CPU workers сохраняются для нового ID, при resume используются сохранённые параметры. Epochs, LR, rank, seeds остаются в YAML snapshot, а не в секретном .env. Перед --allow-api-upload проверьте разрешение на передачу и удалите персональные данные из входа; эвристическое удаление email, телефонов и ID заказов в запросе не является гарантией удаления имён/адресов. Для приватных данных используйте доверенный локальный endpoint. Не отправляйте test.

Быстрая проверка API: добавьте --limit 10 и отдельный ID. Запустите снова с теми же параметрами для продолжения незавершённых запросов. Ошибки сохраняются в CSV; API вызывается до 3 раз.

Regex режим без API:

    python3 -m scripts.label_pipeline prepare --id regex-001 --mode regex

## 2. Проверить метки

Откройте labeling/llm-001/review.csv в текстовом редакторе или импортируйте в таблицу все колонки как текст (текст отзывов непроверенный, не включайте интерпретацию формул).
Строки имеют id,text,product,problem_type,customer_request,language,reply,relevant,decision,error.
Можно бегло просмотреть разметку в терминале: python3 -m scripts.label_pipeline preview --id llm-001 --limit 20 (добавляйте --offset 20 для следующей страницы). Если устраивает, не редактируйте CSV; используйте --approve-all при запуске. Это массовое принятие автоматических меток, а не индивидуальная ручная разметка. При необходимости исправьте четыре метки и reply; decision=approve для принятого, reject для неподходящего. Нельзя изменять id или текст. Незавершённые или ошибочные черновики не принимаются автоматически. Изменения исходных предложений хранятся отдельно.
Не редактируйте CSV во время prepare.

## 3. Запустить

    python3 -m scripts.label_pipeline start --id llm-001 --approve-all
    docker compose logs -f experiments

Создаётся новый runs/llm-001/data/processed/ с заново сформированными train_pool_labeled.jsonl, train.jsonl, validation.jsonl, holdout.jsonl и split_manifest.json. Разделение по source.group примерно 70/15/15 (точная доля зависит от размеров групп); группы не пересекаются. Все три метода используют один snapshot и одну validation. Корневой data/processed и старые runs не меняются. Regex автоматически использует только smoke. Для индивидуального подтверждения вместо массового можно не передавать --approve-all. Validation и holdout размечены teacher-моделью, если не проверены отдельно человеком: это оценка согласия с teacher, не независимый ручной test. Test не запускается. Перед академическим исследованием нужна отдельная, вручную размеченная и замороженная тестовая выборка, проверка утечек и лицензий.

Для проверки только пайплайна без человека и API:
    python3 -m scripts.label_pipeline prepare --id smoke-regex --mode regex --limit 128
    python3 -m scripts.label_pipeline start --id smoke-regex
    docker compose --profile smoke logs -f smoke

Это smoke, не научный эксперимент. Продолжение:
    python3 -m scripts.experimentctl resume llm-001
Остановка:
    python3 -m scripts.experimentctl stop

## 4. Grafana

http://localhost:3000/d/final-dl-comparison — новый dashboard. Experiment ID поддерживает выбор нескольких ID. Данные о подготовке (Regex/LLM) не экспортируются в Grafana; только Prompting, LoRA и QLoRA. Графики обновляются каждые 5 секунд: validation prefix accuracy, accuracy на мини-выборке, итоговая validation accuracy по каждой модели и seed, языкам/полям, средние по seed, JSON, latency, GPU, loss, duration. Диагностический heuristic hallucination сигнал не является ручным Hallucination Rate. Строго различайте prefix, mini и full validation. Для smoke размеры другие. Нельзя сравнивать seed или выборки несовместимо. Не все показатели будут доступны до окончания соответствующей стадии.

## 5. Сброс мониторинга

    python3 -m scripts.reset_grafana --yes

Скрывает текущие старые snapshots в exporter по времени изменения; старый исторический диапазон Prometheus может оставаться видимым.
Для удаления только накопленной истории Prometheus:
    python3 -m scripts.reset_grafana --yes --purge-history

Сохраняются runs, логи, predictions, checkpoints, Grafana volume и конфигурация. Не используйте docker compose down -v, если хотите сохранить другие volumes. После сброса новые записи снова видны. Очистка истории необратима.

## Ограничения

Проверены отбор raw без старого processed, exact/near дедупликация, group split, regex, обработка mock API, массовое принятие и формирование snapshot. CUDA, Docker, Grafana UI и реальный endpoint в среде разработки не доступны. Доступность API, стоимость, schema compliance и производительность проверяются локально. Никакие показатели не сгенерированы как реальные результаты.
