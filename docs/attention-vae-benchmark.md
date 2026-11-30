# Раздельные тесты attention и VAE на LTX-Video 2B

Проверка использует одно фото с цветущими ветками, seed 301, семь шагов и профиль `reference960-3s-fullvae`. Выход — 544×960, 72 кадра при 24 FPS, H.264 CRF 16. Модель LTX-Video 0.9.8 2B Distilled, CPU T5 Q5_K_M и BF16 для DiT и VAE соответствуют [предыдущему контролю](grouped-timesteps.md). Опыты с временными группами и кэшем проекции текста выключены.

| Вариант | Fused self-softmax | Потоковая сборка плиток |
| --- | ---: | ---: |
| Контроль | 0 | 0 |
| Attention | 1 | 0 |
| VAE | 0 | 1 |

- **Attention.** CUDA-операция Candle `softmax_last_dim` объединяет максимум, экспоненту, сумму и нормализацию строки в одном ядре. Оба умножения матриц, масштабирование, FP32, срезы по 512 запросов и все доступные ключи сохраняются. Матрица оценок внимания всё ещё материализуется для каждого среза. [Операции Candle](https://github.com/FerrisMind/candle/blob/d8e9292b78ad82cb76a6ad8b42b4e2f42ae6ff2b/candle-nn/src/ops.rs) · [CUDA-ядро Candle](https://github.com/FerrisMind/candle/blob/d8e9292b78ad82cb76a6ad8b42b4e2f42ae6ff2b/candle-kernels/src/reduce.cu)
- **VAE.** Контроль декодирует все плитки перед сборкой. Потоковый вариант декодирует и смешивает плитки сразу по строкам, сохраняя полностью смешанные плитки текущей и предыдущей строки. Оба варианта выполняют одинаковые вызовы декодера, вертикальное смешивание перед горизонтальным и ту же нарезку. Размер плитки 256×256, пространственный шаг 192. Временное разбиение выключено. [Декодер LTX-Video](https://github.com/Lightricks/LTX-Video/blob/main/ltx_video/models/autoencoders/vae.py) · [Порядок сборки Aster](../integrations/ltx/src/vae_half.rs)

В каждом раунде проверяются три варианта одного бинарника. Порядок `контроль → attention → VAE`, `VAE → контроль → attention`, `attention → VAE → контроль`. Каждый MP4 полностью декодируется для подсчёта кадров и получения SHA-256 потока RGB24. Совпадение хеша доказывает совпадение декодированных кадров на этом входе. Синтетический CUDA-тест отдельно проверяет допустимую численную ошибку self-attention.

Время VAE в журнале включает загрузку его весов, подготовку латентов и весь decode. События CUDA на потоке Candle отдельно измеряют интервалы декодирования плиток и интервалы смешивания, обрезки и конкатенации. Интервалы могут включать ожидание постановки операций в очередь. VRAM — наблюдаемый пик всей RTX 4070, включая другие процессы. Монитор снимает пробу в среднем реже пяти раз в секунду с паузой 200 мс между вызовами. RAM — пиковый working set процесса воркера. [Методика замера CUDA events](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers)

## Как повторить

Используйте релизный CUDA-воркер, собранный с `--features teacher-cuda`. Из корня проекта установите настройки и повторите команду для трёх строк таблицы, задавая новое имя выходного файла для каждого прогона.

```powershell
$env:ASTER_WEIGHT_MODE = 'stream'
$env:ASTER_PROFILE_STAGES = '1'
$env:ASTER_PREFETCH = '1'
$env:ASTER_PREFETCH_EXACT_SLOTS = '1'
$env:ASTER_PREFETCH_RAM_PERCENT = '3'
$env:ASTER_PREFETCH_VRAM_PERCENT = '20'
$env:ASTER_ATTENTION_QUERY_CHUNK = '512'
$env:ASTER_T5_TRIM_PADDING = '1'
$env:ASTER_REUSE_CAPTION = '0'
$env:ASTER_EXPERIMENT_GROUPED_TIMESTEPS = '0'
$env:ASTER_EXPERIMENT_FUSED_SELF_SOFTMAX = '0'
$env:ASTER_EXPERIMENT_VAE_STREAM_TILES = '0'
$photo = 'artifacts/output-size-20261129/blossoms-source.jpg'
$prompt = 'A locked-off macro photograph of white blossoms on flexible branches against a clear blue sky. A light breeze bends the slender stems and the attached flowers sway back together. Crisp petals and stamens, natural sunlight.'
$out = "artifacts/attention-vae-$(Get-Date -Format yyyyMMdd-HHmmss).mp4"
.\target\release\aster.exe quality --prompt $prompt --output $out --worker .\target\ltx\release\aster-ltx.exe --models models/ltx-0.9.8-2b --profile reference960-3s-fullvae --image $photo --seed 301 --width 544 --height 960 --quality high *> "$out.log"
if ($LASTEXITCODE -ne 0) { throw "Проверьте $out.log" }
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_read_frames -of json $out
ffmpeg -nostdin -v error -xerror -i $out -map 0:v:0 -pix_fmt rgb24 -f hash -hash sha256 -
```

## Результаты 544×960

RTX 4070, 12 282 МиБ, драйвер 610.88, CUDA Toolkit 12.6.85. В таблице медианы трёх прогонов для времени и пика VAE VRAM. Для общего пика VRAM и пика working set указан максимум из трёх. Время генерации отсчитывается после проверки хешей весов и включает экспорт MP4. В контрольных запусках дополнительное время этой проверки и подготовки составляло от 5,5 до 46,2 с. Два прерванных запуска третьего раунда повторены с тем же бинарником и теми же настройками. Таблица содержит только завершившиеся прогоны.

| Режим | Генерация, с | DiT, с | VAE, с | Декодирование плиток, с | Сборка плиток, мс | Пик VRAM, МиБ | Пик VRAM этапа VAE, МиБ | Пик RAM, МиБ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Контроль | 71,193 | 47,132 | 12,779 | 12,311 | 19,46 | 5654 | 3024 | 1127 |
| Fused self-softmax | 51,848 | 27,642 | 12,778 | 12,317 | 19,95 | 5829 | 3058 | 1127 |
| Потоковая сборка VAE | 72,309 | 47,558 | 13,137 | 12,673 | 19,64 | 5851 | 3096 | 1127 |

**Attention.** Медианное время генерации сократилось на 19,345 с или 27,2%. DiT сократился на 19,490 с или 41,4%. Выигрыш по трём парам составил 17,306–20,446 с генерации. Оба матричных умножения, число проходов и доступные каждому запросу ключи совпадают с контролем. Уменьшились операции и промежуточные записи softmax. Пик VRAM не уменьшился стабильно. Среди прогонов максимум вырос на 175 МиБ при меняющейся фоновой нагрузке.

Хеш потока RGB с fused softmax совпал во всех трёх повторах, но отличается от контрольного. FFmpeg измерил средний PSNR 28,71 дБ по RGB и минимум 26,49 дБ. На кадрах 0, 12, 35 и 60 сохранилась композиция. Положение цветков и мелкие детали различаются. Этот результат подтверждает выигрыш времени и оставляет визуальную приемлемость отдельным вопросом. [Кадры рядом](../artifacts/attention-vae-20261129/attention-contact.png) · [Кадр 35 в исходном размере](../artifacts/attention-vae-20261129/attention-frame-35.png)

**VAE.** В контрольном запуске с медианным временем 12,779 с CUDA-интервалы декодирования 15 плиток составили 12,311 с. На сборку ушло 19,46 мс, около 0,15% времени этапа. Потоковый вариант сохранил все 72 кадра побитово. Парная разница времени VAE составила +431, −32 и +669 мс, а пика VRAM этапа −47, +72 и +196 МиБ. Повторяемого преимущества по времени или памяти в этой нагрузке не обнаружено.

Контроль и потоковый VAE совпали с прежним эталоном `aff8d68efde15bed691896dc6c353a6bd560f51f2563ee17a772c62afd5320ef`. Для fused softmax получен `428871bd39db85d4390e220695553a8b2b7837b45b7cfc99b2a2d5f386a7e241`. Оба режима остаются опциональными. Для дальнейшего ускорения VAE измерения указывают на сам декодер плиток, прежде всего операции свёртки. Полностью слитое ядро attention и более точные профили внутренних операций остаются отдельными опытами.

[Сырые замеры девяти запусков](../artifacts/attention-vae-20261129/metrics.csv) · [Бинарники и настройки](../artifacts/attention-vae-20261129/environment.json) · [Контрольный MP4](../artifacts/attention-vae-20261129/baseline-1.mp4) · [MP4 с fused softmax](../artifacts/attention-vae-20261129/attention-1.mp4) · [MP4 с потоковым VAE](../artifacts/attention-vae-20261129/vae-1.mp4)

## Независимая проверка 704×384

Второй вход — фото человека у такси из `artifacts/quality-reference/portrait-crop.png`. Профиль `reference704-fullvae`, seed 44, 25 кадров при 24 FPS, CRF 23, тот же 2B checkpoint. Prompt `The man looks up from his phone and smiles slightly. The camera stays still.` Выполнено по одному прогону на вариант.

| Режим | Генерация, с | DiT, с | VAE, с | Сборка двух плиток, мс | Пик VRAM, МиБ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Контроль | 18,651 | 7,575 | 1,986 | 0,757 | 3797 |
| Fused self-softmax | 18,198 | 6,810 | 1,965 | 0,768 | 3771 |
| Потоковая сборка VAE | 18,431 | 7,626 | 1,992 | 0,738 | 3777 |

Контроль и потоковый VAE совпали с прежним эталоном `c30400bd4efb7549011f8dd3d570b8e678a42e68978b3299d89160b196cbfb5d`. У fused softmax другой RGB-хеш и PSNR 31,59 дБ. На кадрах 0, 12 и 24 видны небольшие различия положения головы, рук и деталей машины. Для оценки стабильности времени на этом размере нужны дополнительные прогоны. [Сырые метрики](../artifacts/attention-vae-20261129/portrait.csv) · [Кадры рядом](../artifacts/attention-vae-20261129/portrait-contact.png)

## Автоматические проверки

CUDA-тест с 519 токенами, двумя головами и неоднородным последним срезом проверил конечность результата и абсолютное отклонение менее `2e-6` на синтетическом FP32-входе. Микробенчмарк с подготовленными Q, K, V формы `[1, 32, 5100, 64]` измерил медиану одного вызова self-attention за три прогона после разогрева. Контроль занял 180,23 мс, вариант с CUDA softmax — 80,31 мс. Интервал включает оба умножения, срезы, softmax и сборку результата. Тест VAE проверил вертикальное и горизонтальное смешивание в точке пересечения границ, обрезанные крайние плитки и размер кадра на F32 и BF16.

Прошли 43 теста CUDA-воркера, 37 штатных тестов основного workspace и две проверки MP4 с локальным FFmpeg. Форматирование и Clippy прошли в обоих workspace. После итоговой сборки оба экспериментальных режима снова сгенерировали портрет 704×384 с теми же RGB-хешами, что и в таблице. [Журнал тестов CUDA](../artifacts/attention-vae-20261129/cuda-tests.log) · [Проверка итогового бинарника](../artifacts/attention-vae-20261129/final-validation.stdout.log)
