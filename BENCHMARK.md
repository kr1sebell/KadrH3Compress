# Measurement notes / Условия замера

Windows · RTX 3090 24 GiB · RAM 64 GiB · ComfyUI 0.46.0 (a277b5b) · PyTorch 2.14.1+cu130 · comfy-kitchen 0.2.41 · comfy-aimdo 0.6.0

## Lighthouse · 1472 × 832 · 124 frames · 24 fps

[Workflow](example_workflows/Lighthouse.json) · [Compressed result](examples/lighthouse/result.mp4)

| | Standard | 0.3.1 | Standard H3 + streamed Qwen | 0.4.0 + streamed Qwen |
|---|---:|---:|---:|---:|
| H3 checkpoint | 19.53 GiB | 17.10 GiB | 19.53 GiB | 17.10 GiB |
| Peak process RAM (RSS) | 19.21 GiB | 23.98 GiB | 19.17 GiB | 10.29 GiB |
| Peak process RAM during H3 sampling | 17.46 GiB | 21.94 GiB | 17.42 GiB | 6.68 GiB |
| Peak VRAM across the run | 13.57 GiB | 13.53 GiB | 13.57 GiB | 12.14 GiB |
| Peak VRAM during input preparation and Qwen | 13.53 GiB | 13.53 GiB | 10.27 GiB | 10.27 GiB |
| Peak VRAM during H3 sampling | 13.57 GiB | 12.31 GiB | 13.57 GiB | 12.14 GiB |
| Peak VRAM during decoding | 8.48 GiB | 7.06 GiB | 8.48 GiB | 6.05 GiB |
| H3 setup | 1.84 s | 49.75 s | 1.05 s | 3.94 s |
| Sampling including initialization | 108.77 s | 107.48 s | 102.06 s | 102.53 s |
| Whole graph including save | 165.28 s | 214.22 s | 158.58 s | 161.41 s |

## How to read the results

- Compare columns 1 and 4 for the full workflow. Compare 3 and 4 to isolate the H3 loaders using the same streamed Qwen. Column 2 records the previous release with the standard Qwen loader.
- Both controls use ComfyUI UNETLoader and KJNodes FFN chunking. The packed runs use `gpu_gib = 1`. Version 0.4.0 uses four pinned host buffers. Uncached matrices are reread on each step, so SSD speed and OS caching affect elapsed time. The Qwen node reads only the token rows it needs and releases groups of decoder layers after use.
- One fresh ComfyUI process per column using PromptExecutor and local model paths. All runs used the bundled images, prompt, seed 42, Ref2VA pruned INT8 ConvRot, Qwen INT8, video VAE INT8, audio VAE FP32, Pi-H3 1.5, four Euler steps, standard Spark (speed, no drop_k), two FFN chunks and DynamicVRAM with `--vram-headroom 9.5 --disable-comfy-compiler`. No studio nodes. Physical 16 GiB cards remain untested.
- NVML samples memory across the GPU about every 23 ms. Process RSS is sampled about every 230 ms and excludes the system file cache. Brief peaks can be missed. Stage times follow node boundaries. Standard loading can defer work into sampling. Graph time includes saving and excludes starting ComfyUI and one-time conversion. Small timing differences need repeated measurements.

## Как читать результаты

- Сравните столбцы 1 и 4 для всего графа. Столбцы 3 и 4 показывают вклад загрузчика H3 при одинаковом потоковом Qwen. Во втором столбце приведена прошлая версия со штатным Qwen.
- В обоих контрольных запусках использованы UNETLoader и деление FFN из KJNodes. Для архива задано `gpu_gib = 1`. Версия 0.4.0 читает матрицы в четыре закреплённых буфера. Матрицы вне кэша GPU перечитываются на каждом шаге, поэтому на время влияют скорость SSD и файловый кэш ОС. Нода Qwen выбирает нужные строки таблицы токенов и освобождает память по мере расчёта групп слоёв.
- Для каждого столбца запущен отдельный процесс ComfyUI с PromptExecutor и локальными путями к моделям. Во всех запусках одинаковые изображения из комплекта, промпт, сид 42, Ref2VA pruned INT8 ConvRot, Qwen INT8, видео VAE INT8, аудио VAE FP32, Pi-H3 1.5, четыре шага Euler, стандартный Spark (speed, без drop_k), FFN в две части и DynamicVRAM с `--vram-headroom 9.5 --disable-comfy-compiler`. Ноды студии отключены. Карта на 16 ГиБ физически не проверялась.
- Интервал измерений памяти всей видеокарты через NVML около 23 мс. Для оперативной памяти процесса (RSS) интервал около 230 мс, файловый кэш ОС в неё не входит. Краткие пики могут быть пропущены. Время этапов измерено по границам нод. Штатный загрузчик может откладывать работу до сэмплинга. Общее время включает сохранение ролика. Старт ComfyUI и однократная конвертация исключены. Небольшая разница во времени требует повторных измерений.

## Verification / Проверка

- Checkpoint SHA-256 after restoring all 932 tensors / SHA-256 после восстановления всех 932 тензоров — `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779`. 20 970 379 616 → 18 365 684 582 bytes.
- Decoded video and audio hashes matched between 0.3.1 and 0.4.0 in this example. They also matched between the two standard H3 runs. Standard and compressed video differed (FFmpeg SSIM 0.949085, 124 frames). SSIM measures similarity. It cannot rank visual quality.
- Для этого примера у 0.3.1 и 0.4.0 совпали хеши декодированных кадров и звука. В двух запусках штатной H3 эти хеши также совпали между собой. Ролики штатного и сжатого загрузчиков различаются. SSIM по 124 кадрам в FFmpeg составил 0,949085. Это мера сходства, по ней нельзя определить, какой ролик лучше.
