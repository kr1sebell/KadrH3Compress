# Kadr H3 Compress

[English](README.md) · [Русский](README.ru.md) · **v0.1.0 preview**

Standalone ComfyUI custom nodes for **MiniMax H3 Ref2VA pruned INT8 ConvRot**. No weights, external services, studio files or automatic downloads. The archive is lossless at the checkpoint level. Sampling can yield slightly different latents.

## One measured run

| | Standard / Штатно | Kadr H3 Compress |
|---|---:|---:|
| Checkpoint / Файл весов | 19.53 GiB | 17.10 GiB |
| Qwen stage / Этап Qwen | 23.25 GiB | 13.75 GiB |
| H3 sampling / Генерация H3 | 23.30 GiB | 12.36 GiB |
| Sampling time / Время сэмплера | 156.64 s | 162.56 s |
| Graph time / Время графа | 224.25 s | 279.33 s |

832 × 1472 · 158 frames · two references · π 1.5 · 4 steps · Spark drop_k. The test ran on a 24 GiB RTX 3090 with 9.5 GiB extra headroom. **Physical 16 GiB cards remain unverified.** The Qwen reduction comes from DynamicVRAM. H3 streams compressed weights from system RAM. Loading the archive took 50.5 s, included in graph time. [Measurement details](BENCHMARK.md).

## Quick start

Download the ZIP and extract it so that `ComfyUI/custom_nodes/KadrH3Compress/__init__.py` exists. Remove the branch suffix from the extracted folder name. Use a single copy. If you already have a trusted archive, go straight to [the loader template](examples/loader.json). Otherwise start with [the converter](examples/convert.json).

## Installation

Restart ComfyUI. Find Kadr/H3 in the node menu. This preview uses the host PyTorch, NumPy and ComfyUI libraries. No pip installation is required on the tested stack.

Test environment · Windows, RTX 3090, ComfyUI 0.46.0 (a277b5b), torch 2.14.1+cu130 with NVRTC and torch.cuda._compile_kernel, comfy-kitchen 0.2.41, comfy-aimdo 0.6.0. Requires dynamic VRAM, native minimax support and an NVIDIA Ampere or newer GPU. Other stacks are unverified. The π adapter dropdown requires ComfyUI-piFlow when enabled. Spark requires its own nodes. Neither dependency is bundled. Keep the existing H3 workflow and its Qwen and VAE files.

## Use

1. Place minimax_h3_ref2va_pruned_int8_convrot.safetensors in models/diffusion_models. Allow at least 19 GiB of free disk space and close other GPU workloads. Open examples/convert.json, select the source, run once. The conversion reads one tensor at a time and checks the reconstructed SHA-256 before publishing a sibling .kadrh3. Existing archives are not overwritten. Skip conversion if you have a trusted .kadrh3 already.
2. Refresh ComfyUI's model list. Copy the loader from examples/loader.json into your workflow. The examples are single-node templates. Select the archive again if it lives in a subdirectory. Connect the positive output of MiniMax H3 Reference to Video to conditioning on the loader AND to your guider. This orders Qwen before the model. Loading a new model unloads previously loaded models.
3. Connect MODEL in place of the original diffusion loader to your H3 shift / attention / sampler chain. MLP chunking is built in. Remove standalone FFN chunk patches. For π choose the adapter in the loader only. Leave none to use the unadapted model. Use a compatible sampler and step schedule. Avoid exporting the streaming MODEL as a checkpoint or applying model merging tools. The 200 streamed weights are shape placeholders until execution.
4. For a **16 GiB GPU** start with gpu_gib = 1 and launch ComfyUI with `--vram-headroom 1.5 --disable-comfy-compiler`. For Windows Portable use run_16gb_portable.cmd inside the installed package instead of the usual launcher. On a **24 GiB GPU** use 9.5 instead of 1.5 to reproduce the constrained test. Headroom reserves free space across the process, not a hard ceiling. Use CLIPLoader type minimax and device default. Qwen uses native dynamic offload. It is not repacked. If necessary reduce gpu_gib to 0, resolution, frame count or reference dimensions. The storage output counts only compressed projection records. Plan for system memory too, 64 GiB installed on the test machine.
5. To uninstall, stop ComfyUI and remove the package folder. Keep the original checkpoint for standard workflows. Full Ref2VA, Kadr blends, BF16 and other formats are outside this preview.


## Troubleshooting

- Empty archive list — check the extension and diffusion_models search paths. Refresh after conversion.
- Missing _compile_kernel or dynamic patcher — compare versions above. Disable GPU-only mode and enable DynamicVRAM.
- No π loader — install ComfyUI-piFlow separately or choose none with an appropriate sampling schedule.
- Memory pressure — lower gpu_gib first. This only changes where weights reside. Activation memory depends on sequence length.

## Contributing

Issues and pull requests are welcome. For memory benchmarks include the GPU, driver, ComfyUI and PyTorch versions, frame size and count, reference count, launch flags and peak VRAM by stage. Remove private paths and media before sharing logs.

## License

[MIT](LICENSE) © 2026 Bel0g0r. This license covers the original code and documentation of this package. ComfyUI, model weights and third-party dependencies retain their own licenses.
