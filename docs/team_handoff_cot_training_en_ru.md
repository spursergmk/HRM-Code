# HRM-Code Dataset, Training Run, and CoT-LLM Teammate Handoff

## English version

### 1. What we are trying to do

We started from the public `HRM-Text-1B` checkpoint and continued pretraining it
on source code to obtain an early `HRM-Code` model. This is still a small pilot,
not a mature coding model. Its purpose is to establish a reproducible pipeline,
measure whether code adaptation helps, and prepare the HRM side of the proposal.

The proposal also requires a comparable CoT LLM baseline. “CoT LLM” is not the
name of a specific model and CoT is not a separate network architecture. In
practice, it usually means an autoregressive Transformer that can explicitly
generate intermediate reasoning before producing the final function or patch.

### 2. Where the training dataset came from

The source family is `bigcode/starcoderdata`. We streamed source files from 13
language subsets:

- C, C++, C#;
- Go, Java, JavaScript, TypeScript;
- Python, Ruby, Rust;
- PHP, Shell, SQL.

The corpus was not downloaded and accepted blindly. Each file passed a cleaning
pipeline:

1. normalize byte-order marks, line endings, and final newlines;
2. reject empty files, NUL-containing files, files below 100 bytes, and files
   above 1,000,000 bytes;
3. reject extreme line lengths and suspiciously large average line lengths;
4. reject common vendor, dependency, generated, cache, build, and minified
   paths/files;
5. scan for a small explicit set of private-key and access-token patterns;
6. normalize content and perform global exact deduplication using SHA-256;
7. assign the whole repository to train, validation, or test with a stable
   SHA-256 hash of `repo_name`, so files from one repository do not cross splits;
8. write bounded Parquet shards and record integrity hashes.

This is conservative syntactic cleaning. It does not provide semantic quality
filtering, compilation checks, near-duplicate detection, or comprehensive secret
scanning.

### 3. Audited clean-corpus statistics

| Statistic | Value |
|---|---:|
| Clean files | 97,976 |
| Train files | 97,580 |
| Validation files | 211 |
| Test files | 185 |
| Train repositories | 90,859 |
| Validation repositories | 196 |
| Test repositories | 171 |
| Repository overlap across splits | 0 |
| Normalized exact duplicates | 0 |
| Exact benchmark fingerprint matches | 0 |
| Clean train source bytes | 398,491,469 |
| Largest language share | Python, 29.94% |
| Largest repository share | 0.2424% |

The benchmark fingerprint audit covered 3,141 stored prompt/solution/test
fingerprints and found no exact normalized file match. This does not exclude
near-duplicates or benchmark fragments embedded inside larger files.

All 97,976 rows have `license=unknown`. Therefore this corpus and checkpoints
trained on it are private research artifacts. They must not be publicly
released or described as commercially usable until license provenance is
reconstructed.

### 4. How clean files became training samples

We used the tokenizer distributed with `HRM-Text-1B`. Every source file was
converted into one or more PrefixLM continuation examples.

The visible instruction contains:

- the programming language;
- repository name;
- file path;
- up to 256 tokens of immediately preceding code;
- a request to continue the source-code segment.

The target is the following code span plus an end token. Loss is applied only
to the target region, not to the metadata/instruction prefix. Long files are
split into sequential continuation chunks rather than discarded.

The maximum stored sample length is 4,096 tokens. After the autoregressive
shift, the runtime context is also at most 4,096. The length distribution shows
that many examples reach this limit, so the current corpus teaches local code
continuation rather than reliable long-repository reasoning.

### 5. Prepared data statistics

| Prepared split | Samples | Stored tokens | Mean length | Maximum |
|---|---:|---:|---:|---:|
| Train | 113,736 | 151,642,367 | 1,333.28 | 4,096 |
| Validation | 342 | 717,140 | 2,096.90 | 4,096 |

For train samples, P50 length is 694 tokens and P90/P95/P99 are all 4,096.
The prepared data and its index arrays were checked against metadata and saved
with SHA-256 hashes.

### 6. HRM-Code model and training configuration

| Item | Configuration |
|---|---|
| Starting checkpoint | `HRM-Text-1B` |
| Trainable parameters | 1,182,793,728 |
| Objective | PrefixLM code continuation, target-only loss |
| Context | 4,096 runtime tokens |
| Epochs | 1 |
| Complete optimizer steps | 4,627 |
| Effective consumed positions | 151,617,536 |
| Dropped incomplete tail | 24,831 tokens |
| Global token batch | 32,768 |
| Micro-batch | 1,024 tokens |
| Gradient accumulation | 32 micro-batches |
| Precision | BF16 |
| Attention | PyTorch SDPA PrefixLM backend |
| Learning rate | `2e-5` |
| LR schedule | 50-step linear warmup, then cosine decay |
| Minimum LR ratio | 0.1 |
| Optimizer | AdamATan2 |
| Betas | 0.9, 0.95 |
| Weight decay | 0.1 |
| EMA | disabled |
| HRM recurrent/BP steps | fixed at 2 |
| Main log interval | every 5 optimizer steps |
| Model-only milestones | 50M and 100M consumed tokens |
| Final artifact | model + optimizer checkpoint after the epoch |

The untouched HRM-Text aggregate validation reference was measured over 296
complete batches:

- validation loss: `1.7345972`;
- next-token accuracy: `0.7103467`;
- exact whole-response accuracy: `0`.

These are language-modeling metrics, not HumanEval pass@1 or SWE-bench resolved
rate.

### 7. Training time and current status

The stable observed speed was approximately 20-21 seconds per optimizer step on
one GPU with about 95 GB of memory. An uninterrupted 4,627-step run is therefore
approximately 26-28 hours including ordinary checkpoint overhead.

The first attempt was interrupted by an infrastructure billing event:

- a complete weights-only checkpoint was saved at step 1,526;
- this corresponds to 50,003,968 consumed token positions;
- the process later reached logged step 2,360 after about 13 hours 21 minutes;
- steps 1,527-2,360 after the last checkpoint were lost.

Recovery now loads the 50M model weights, deterministically skips the first
1,526 data steps, resets the optimizer, applies a 50-step recovery warmup, and
continues to global step 4,627. It must be reported as a warm-start recovery,
not an exact resume, because Adam moments and RNG state were not saved. The
recovery needs roughly 18-20 additional hours.

### 8. My judgment about the CoT LLM task

The early HRM-Code model should not be treated as if it were directly comparable
to a fully mature industrial code model trained on trillions of tokens. A
frozen mature model is useful as a practical reference, but it does not isolate
architecture or adaptation effects.

The more informative teammate task is:

```text
Transformer-start
    -> continuation pretraining on the same accepted code corpus
    -> one loadable CoT-capable Transformer-Code model
```

Recommended direction:

1. choose an open-weight autoregressive Transformer near 1-1.6B parameters;
2. prefer a general instruction-capable starting model if explicit CoT behavior
   is required, rather than an already highly mature code-specialized model;
3. evaluate the untouched starting checkpoint first;
4. continue pretraining it on the same clean file manifest and repository
   splits, using its native tokenizer and a 4K maximum context;
5. report exactly how many native-token positions, examples, bytes, steps, and
   estimated compute were consumed;
6. evaluate the resulting model with the same HumanEval and SWE-bench/Lite
   infrastructure as HRM-Code.

A possible starting family is a roughly 1.5B general instruction Transformer,
but this is not mandatory. Using a native tokenizer is important: forcing the
HRM tokenizer onto a pretrained Transformer would invalidate its embedding and
output layers. Because tokenizers differ, cross-model token loss is not a fair
primary comparison; use paired downstream outcomes and each model's pre/post
improvement.

Raw-code continuation pretraining may weaken instruction-following or CoT
behavior. The teammate may explore a base checkpoint, an instruction checkpoint,
a short retention mixture, or a small post-CPT instruction-recovery stage, as
long as every additional dataset and training stage is clearly documented.

### 9. Freedom to explore

The teammate is not required to reproduce one exact model choice. She may
select another checkpoint, optimizer, implementation, or retention method if it
follows the project logic and can be defended. The model does not need to beat
HRM-Code or a mature coding model. A negative result is acceptable.

The non-negotiable conditions are:

- open and documented starting weights;
- a parameter scale reasonably comparable to 1.18B HRM;
- no train/validation/test leakage;
- exact starting revision, license, tokenizer, data version, seed, context,
  optimizer, schedule, step/token budget, and hardware class recorded;
- before-versus-after measurements;
- one final model that can be loaded and can generate code;
- enough instruction/CoT behavior to run the shared evaluation prompt, or a
  clear documented finding that raw CPT destroyed that behavior.

### 10. Minimum deliverable

“Deliver one model” means providing:

1. model weights in a standard loadable format, preferably safetensors;
2. tokenizer and model configuration;
3. exact base-model repository and pinned revision;
4. training configuration and command;
5. data manifest/version and consumed-token/example accounting;
6. training log, runtime, peak memory, and final checkpoint checksum;
7. starting and final validation results;
8. at least several saved generation examples showing whether CoT-style
   reasoning and final code/patch formatting work;
9. a short model card describing limitations and whether instruction ability
   was retained.

The primary goal is a reproducible, inspectable model artifact that fits the
experimental logic. It is not necessary to claim success before common
HumanEval and SWE-bench/Lite evaluation is complete.

---

## Русская версия

### 1. Цель нашей работы

Мы взяли открытый чекпоинт `HRM-Text-1B` и продолжили его предобучение на
исходном коде, чтобы получить раннюю версию `HRM-Code`. Это пока небольшой
пилотный эксперимент, а не зрелая модель для программирования. Его цель -
создать воспроизводимый pipeline, проверить пользу адаптации к коду и
подготовить HRM-часть эксперимента из proposal.

В proposal также требуется сопоставимый baseline в виде CoT LLM. `CoT LLM` -
не название конкретной модели, а CoT - не отдельная архитектура сети. Обычно
это авторегрессионный Transformer, который явно генерирует промежуточные
рассуждения, а затем финальную функцию или patch.

### 2. Происхождение обучающего датасета

Исходное семейство данных - `bigcode/starcoderdata`. Мы потоково обработали
исходные файлы из 13 языковых подмножеств:

- C, C++, C#;
- Go, Java, JavaScript, TypeScript;
- Python, Ruby, Rust;
- PHP, Shell, SQL.

Файлы не принимались без проверки. Pipeline очистки выполнял следующие шаги:

1. нормализация BOM, переводов строк и завершающих переводов строк;
2. удаление пустых файлов, файлов с NUL, файлов меньше 100 байт и больше
   1 000 000 байт;
3. удаление файлов с экстремально длинными строками или подозрительно большой
   средней длиной строки;
4. удаление vendor/dependency/generated/cache/build/minified файлов и путей;
5. ограниченное сканирование шаблонов приватных ключей и access token;
6. нормализация содержимого и глобальная точная дедупликация по SHA-256;
7. назначение всего репозитория в train, validation или test через стабильный
   SHA-256 от `repo_name`, чтобы файлы одного репозитория не попадали в разные
   split;
8. запись ограниченных по размеру Parquet shard и integrity hash.

Это консервативная синтаксическая очистка. Она не включает семантическую оценку
качества, компиляцию, поиск near-duplicate или полный поиск секретов.

### 3. Результаты аудита очищенного корпуса

| Показатель | Значение |
|---|---:|
| Всего чистых файлов | 97 976 |
| Train-файлы | 97 580 |
| Validation-файлы | 211 |
| Test-файлы | 185 |
| Train-репозитории | 90 859 |
| Validation-репозитории | 196 |
| Test-репозитории | 171 |
| Пересечение репозиториев между split | 0 |
| Точные дубликаты после нормализации | 0 |
| Точные совпадения с benchmark fingerprint | 0 |
| Нормализованные байты train-кода | 398 491 469 |
| Максимальная доля языка | Python, 29,94% |
| Максимальная доля одного репозитория | 0,2424% |

Проверка benchmark contamination использовала 3 141 сохранённый fingerprint
prompt/solution/test и не нашла точных совпадений целых нормализованных файлов.
Это не исключает near-duplicate или фрагменты benchmark внутри больших файлов.

У всех 97 976 строк `license=unknown`. Поэтому корпус и обученные на нём
чекпоинты являются только приватными исследовательскими артефактами. Их нельзя
публично распространять или объявлять пригодными для коммерческого использования,
пока происхождение лицензий не будет восстановлено.

### 4. Как файлы были преобразованы в обучающие примеры

Мы использовали tokenizer из `HRM-Text-1B`. Каждый исходный файл превращался в
один или несколько примеров продолжения PrefixLM.

Видимая модели инструкция содержит:

- язык программирования;
- имя репозитория;
- путь к файлу;
- до 256 токенов непосредственно предшествующего кода;
- просьбу продолжить сегмент исходного кода.

Target - следующий фрагмент кода и end token. Loss считается только на target,
а не на metadata/instruction prefix. Длинные файлы делятся на последовательные
фрагменты, а не удаляются.

Максимальная сохранённая длина примера - 4 096 токенов. После
авторегрессионного сдвига runtime context также не превышает 4 096. Многие
примеры достигают этого предела, поэтому текущий корпус в основном обучает
локальному продолжению кода, а не надёжному reasoning по длинному репозиторию.

### 5. Статистика подготовленных данных

| Split | Примеры | Сохранённые токены | Средняя длина | Максимум |
|---|---:|---:|---:|---:|
| Train | 113 736 | 151 642 367 | 1 333,28 | 4 096 |
| Validation | 342 | 717 140 | 2 096,90 | 4 096 |

Для train P50 равен 694 токенам, а P90/P95/P99 равны 4 096. Данные, metadata и
index arrays прошли проверку и имеют сохранённые SHA-256.

### 6. Модель HRM-Code и конфигурация обучения

| Параметр | Конфигурация |
|---|---|
| Начальный checkpoint | `HRM-Text-1B` |
| Обучаемые параметры | 1 182 793 728 |
| Objective | PrefixLM continuation, loss только по target |
| Context | 4 096 runtime-токенов |
| Epochs | 1 |
| Полные optimizer steps | 4 627 |
| Эффективно обработанные позиции | 151 617 536 |
| Отброшенный неполный хвост | 24 831 токен |
| Global token batch | 32 768 |
| Micro-batch | 1 024 токена |
| Gradient accumulation | 32 micro-batch |
| Precision | BF16 |
| Attention | PyTorch SDPA PrefixLM |
| Learning rate | `2e-5` |
| LR schedule | 50-step linear warmup, затем cosine decay |
| Minimum LR ratio | 0,1 |
| Optimizer | AdamATan2 |
| Betas | 0,9 и 0,95 |
| Weight decay | 0,1 |
| EMA | выключена |
| HRM recurrent/BP steps | фиксированно 2 |
| Log interval | каждые 5 optimizer steps |
| Model-only milestones | 50M и 100M обработанных токенов |
| Финальный артефакт | model + optimizer после epoch |

Исходная модель HRM-Text была оценена на 296 полных validation batch:

- validation loss: `1.7345972`;
- next-token accuracy: `0.7103467`;
- exact whole-response accuracy: `0`.

Это метрики языкового моделирования, а не HumanEval pass@1 или SWE-bench
resolved rate.

### 7. Время обучения и текущий статус

Стабильная скорость составляла около 20-21 секунды на optimizer step на одной
GPU примерно с 95 GB памяти. Полный непрерывный run из 4 627 steps занимает
примерно 26-28 часов с обычными затратами на checkpoints.

Первая попытка была остановлена из-за инфраструктурного события, связанного с
оплатой:

- полный weights-only checkpoint сохранён на step 1 526;
- это соответствует 50 003 968 обработанным token positions;
- процесс достиг logged step 2 360 примерно за 13 часов 21 минуту;
- steps 1 527-2 360 после последнего checkpoint были потеряны.

Recovery загружает веса 50M, детерминированно пропускает первые 1 526 data
steps, сбрасывает optimizer, выполняет 50-step recovery warmup и продолжает до
global step 4 627. Это нужно описывать как warm-start recovery, а не exact
resume, поскольку Adam moments и RNG state не были сохранены. Для recovery
потребуется ещё примерно 18-20 часов.

### 8. Моё решение по задаче CoT LLM

Раннюю HRM-Code нельзя считать напрямую сопоставимой со зрелой промышленной
code model, обученной на триллионах токенов. Замороженная зрелая модель полезна
как practical reference, но такой результат не изолирует влияние архитектуры
или нашей адаптации.

Более информативная задача для teammate:

```text
Transformer-start
    -> continuation pretraining на том же принятом корпусе кода
    -> одна загружаемая CoT-capable модель Transformer-Code
```

Рекомендуемое направление:

1. выбрать open-weight авторегрессионный Transformer примерно 1-1,6B
   параметров;
2. если нужен явный CoT, предпочесть general instruction-capable checkpoint, а
   не уже полностью зрелую code-specialized модель;
3. сначала оценить исходный checkpoint;
4. продолжить его предобучение на том же manifest чистых файлов и тех же
   repository split, используя его native tokenizer и максимум 4K context;
5. точно записать число native tokens, примеров, байтов, steps и оценку compute;
6. оценить итоговую модель в той же инфраструктуре HumanEval и
   SWE-bench/Lite, что и HRM-Code.

Возможный выбор - general instruction Transformer примерно 1,5B, но это не
обязательное требование. Native tokenizer важен: принудительное использование
HRM tokenizer разрушит согласованность pretrained embedding и output layers.
Из-за разных tokenizer нельзя считать cross-model token loss основной честной
метрикой; важнее paired downstream outcomes и изменение каждой модели до/после
адаптации.

Continuation pretraining на raw code может ухудшить instruction-following и CoT.
Teammate может исследовать base checkpoint, instruction checkpoint, небольшую
retention mixture или короткую instruction-recovery стадию после CPT, если все
дополнительные данные и стадии будут явно документированы.

### 9. Свобода исследования

Teammate не обязана воспроизводить один заранее заданный checkpoint. Она может
выбрать другую начальную модель, optimizer, реализацию или способ сохранения
instruction ability, если решение соответствует логике проекта и его можно
обосновать. Итоговая модель не обязана победить HRM-Code или зрелую code model.
Отрицательный результат допустим.

Обязательные условия:

- открытые и документированные начальные веса;
- размер, разумно сопоставимый с HRM 1,18B;
- отсутствие leakage между train/validation/test;
- запись точной revision, license, tokenizer, версии данных, seed, context,
  optimizer, schedule, token/step budget и класса hardware;
- измерения до и после обучения;
- одна финальная модель, которую можно загрузить и использовать для генерации
  кода;
- достаточное instruction/CoT поведение для общего evaluation prompt либо
  чётко задокументированный вывод, что raw CPT это поведение разрушил.

### 10. Минимальный deliverable

Фраза «передать одну модель» означает предоставить:

1. веса модели в стандартном загружаемом формате, желательно safetensors;
2. tokenizer и model config;
3. точный repository и pinned revision исходной модели;
4. training config и команду запуска;
5. manifest/версию данных и учёт обработанных tokens/examples;
6. training log, runtime, peak memory и checksum финального checkpoint;
7. validation results исходной и финальной модели;
8. несколько сохранённых примеров генерации, показывающих CoT reasoning и
   формат финального кода/patch;
9. краткую model card с ограничениями и состоянием instruction ability.

Главная цель - воспроизводимый и проверяемый model artifact, соответствующий
логике эксперимента. Не нужно заранее заявлять об успехе до общего evaluation на
HumanEval и SWE-bench/Lite.

