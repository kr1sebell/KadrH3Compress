# Measurement notes / Условия замера

Windows · RTX 3090 24 GiB · RAM 64 GiB · ComfyUI 0.46.0 (a277b5b) · PyTorch 2.14.1+cu130 · comfy-kitchen 0.2.41 · comfy-aimdo 0.6.0

| Parameter / Параметр | Value / Значение |
|---|---|
| Model / Модель | Ref2VA pruned INT8 ConvRot |
| Video / Видео | 832 × 1472, 158 frames, 24 fps |
| References / Референсы | 2 |
| Sampler / Сэмплер | Euler, Pi-H3 1.5, 4 steps, Spark drop_k |
| Compressed records / Сжатые матрицы | GPU 0.98 GiB, RAM 14.93 GiB |
| Matrix restores / Распаковки | 200 × 4 = 800 |
| NVML samples / Замеры NVML | 12 922 |
| Peak by stage / Пики по этапам | Qwen 13.75, loader 8.90, sampler 12.36, decode 12.33 GiB |
| Archive / Архив | 18 365 684 582 bytes |
| Source / Исходник | 20 970 379 616 bytes |

**English.** One run per configuration, same project inputs and seed. Standard loader with default memory policy versus compressed loader with gpu_gib 1 and --vram-headroom 9.5. The graph includes reference processing, Qwen, sampling, video and audio decoding and saving. NVML measures total device use at intervals and can miss short peaks. Stages are sequential. The archive restored all 932 tensors and header exactly. The video latent matched the earlier streaming run but differed from the standard loader. The private benchmark inputs are excluded.

**Русский.** По одному прогону с одинаковыми входами и сидом. Штатная загрузка с обычным управлением памятью сравнивалась с загрузчиком gpu_gib 1 и --vram-headroom 9.5. Граф включает референсы, Qwen, генерацию, декодирование видео и звука, сохранение. NVML измеряет занятость всей карты с интервалами и может пропустить короткие пики. Память последовательных этапов не складывается. Все 932 тензора и заголовок восстановлены побайтно. Латент совпал с предыдущим потоковым запуском и отличался от штатного. Личные материалы проекта исключены.
