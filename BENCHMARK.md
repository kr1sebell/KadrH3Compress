# Measurement notes / Условия замера

Windows · RTX 3090 24 GiB · RAM 64 GiB · ComfyUI 0.46.0 (a277b5b) · PyTorch 2.14.1+cu130 · comfy-kitchen 0.2.41 · comfy-aimdo 0.6.0

## Lighthouse · 1472 × 832 · 124 frames · 24 fps

[Workflow](example_workflows/Lighthouse.json) · [Compressed result](examples/lighthouse/result.mp4)

| | Standard loader | Kadr H3 Compress |
|---|---:|---:|
| Peak VRAM across the run | 13.57 GiB | 13.53 GiB |
| Preparation and Qwen | 13.53 GiB | 13.53 GiB |
| Peak VRAM during H3 sampling | 13.57 GiB | 12.31 GiB |
| Peak VRAM during decoding | 8.48 GiB | 7.06 GiB |
| Model setup | 1.84 s | 49.75 s |
| Sampling including initialization | 108.77 s | 107.48 s |
| Whole graph including save | 165.28 s | 214.22 s |
| Peak process RAM (RSS) | 19.21 GiB | 23.98 GiB |

**English.** One fresh ComfyUI process per run. Same bundled inputs, prompt, seed 42, MiniMax H3 Ref2VA pruned INT8 ConvRot, Qwen INT8, video VAE INT8, audio VAE FP32, Pi-H3 1.5, Euler 4 steps, standard Spark (speed, no drop_k), FFN split in two and DynamicVRAM with --vram-headroom 9.5. The control used UNETLoader and KJNodes FFN chunking. The packaged loader used gpu_gib 1. The graph was run through PromptExecutor using local model filenames. NVML samples total GPU memory periodically and can miss brief peaks. Stage times use node boundaries. The standard loader can defer work to sampling. Graph time excludes process startup. The test did not use a physical 16 GiB card.

**Русский.** По одному запуску в отдельных процессах ComfyUI. Одинаковые изображения из пакета, промпт, сид 42, MiniMax H3 Ref2VA pruned INT8 ConvRot, Qwen INT8, видео VAE INT8, аудио VAE FP32, Pi-H3 1.5, Euler на 4 шага, Spark в режиме speed без drop_k, FFN в две части и DynamicVRAM с --vram-headroom 9.5. В контроле использованы UNETLoader и деление FFN из KJNodes. У загрузчика пакета gpu_gib = 1. Граф выполнен через PromptExecutor с локальными именами моделей. NVML замеряет занятость всей видеокарты с интервалами и может пропускать короткие пики. Время этапов измерено по границам нод. Штатный загрузчик может откладывать работу до сэмплинга. Время графа не включает запуск процесса. На физической карте 16 ГиБ этот пример не проверялся.

Checkpoint / Веса: 20 970 379 616 → 18 365 684 582 bytes. SHA-256 verified on conversion. The check covers weights, not sampled video. Проверка SHA-256 при конвертации относится к весам. Побитовое совпадение видео не гарантируется.

SSIM (FFmpeg, 124 decoded frames / 124 декодированных кадра) = 0.949085. This measures similarity, not which clip looks better. Метрика показывает сходство, а не превосходство одного ролика над другим.
