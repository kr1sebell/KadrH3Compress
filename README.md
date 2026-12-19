# Kadr H3 Compress

[English](README.md) · [Русский](README.ru.md) · **v0.4.0 preview**

**Kadr H3 Compress** streams MiniMax H3 weights in ComfyUI. The loader reads compressed matrices from disk into four buffers and restores them on the GPU during generation. A separate Qwen node releases memory after each group of layers.

[Download ZIP](https://github.com/kr1sebell/KadrH3Compress/archive/refs/heads/main.zip) · [Open the Ref2VA workflow](example_workflows/Ref2VA.json) · [Benchmarks](BENCHMARK.md)

## Requirements

This preview supports **Ref2VA pruned INT8 ConvRot** only. Full Ref2VA and BF16 are unsupported. Use ComfyUI with native MiniMax H3 support and DynamicVRAM, an NVIDIA Ampere or newer GPU, and a CUDA build of PyTorch with NVRTC and `torch.cuda._compile_kernel`. See the [tested versions](BENCHMARK.md).

Download weights separately. The starter workflow expects the following files.

```text
ComfyUI/models/
├── diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
├── text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
├── vae/minimax_h3_video_vae_int8_convrot.safetensors
└── vae/minimax_h3_audio_vae_fp32.safetensors
```

## First run

1. Extract the ZIP into `ComfyUI/custom_nodes`. Rename the folder to `KadrH3Compress` and check that it directly contains `__init__.py`. Restart ComfyUI.
2. Drop [convert.json](examples/convert.json) onto the canvas. Select the checkpoint and click **Run**. Allow 19 GiB of free disk space. The converter verifies the reconstructed SHA-256 before saving a sibling `.kadrh3` file. Skip this step if you already have a trusted archive.
3. Refresh the model list and drop [Ref2VA.json](example_workflows/Ref2VA.json) onto the canvas. Check the archive, Qwen and both VAE selections, especially if you use subfolders.
4. Choose an image in **Load Image**. Describe the motion in **MiniMax H3 Reference to Video**, using `<Picture 1>` to refer to your image.
5. Click **Run**. The workflow saves video with audio in `ComfyUI/output/video`. Defaults are 832 × 480, 124 frames at 24 fps.

## Example · The Lighthouse Keeper

The workflow includes two connected images and a prompt. `<Picture 1>` defines the character and `<Picture 2>` sets the scene. A red panda in a yellow raincoat walks along a wet pier and looks up at the lighthouse.

| Character | Setting |
|:---:|:---:|
| ![Keeper](examples/lighthouse/keeper.png) | ![Pier](examples/lighthouse/pier.png) |

After installation and conversion, open one workflow in ComfyUI.

- [Lighthouse-Base.json](example_workflows/Lighthouse-Base.json) uses 20 steps with no extra extensions.
- [Lighthouse.json](example_workflows/Lighthouse.json) uses Pi-H3 1.5 and Spark for a four-step run. See requirements below.

Select your model files and click **Run**. The references load directly from the package. The workflow saves a 1472 × 832 video with 124 frames at 24 fps under `ComfyUI/output/video` with the prefix Lighthouse. The seed is fixed at 42. To substitute a reference, connect the IMAGE output of a Load Image node in place of the corresponding Lighthouse Reference.

[![Frame from the Pi-H3 and Spark run](examples/lighthouse/frame.png)](examples/lighthouse/result.mp4)

[Download the video with audio](examples/lighthouse/result.mp4) · 5.17 s · 24 fps

## Optional acceleration

The **Kadr H3 · Ref2VA (Pi-H3 / Spark)** node has two independent switches. Both default to off.

| Switch | Effect | Requirements |
|---|---|---|
| `use_pi_h3` | Switches from 20 res_multistep steps to 4 Euler steps with the Pi-Flow schedule | [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) and the Pi-H3 1.5 adapter |
| `use_spark` | Enables sparse attention and follows the selected step count | [ComfyUI-Spark-H3](https://github.com/zechengtang/Spark-H3/tree/main/comfyui) for your GPU and CUDA version |

Place `pi_h3_1_5_4step_adapter.safetensors` in `ComfyUI/models/loras`, refresh, and select it under `adapter_name`. The loader ignores this selection when `use_pi_h3` is off. Apply the adapter only once.

Leave `spark_path = none` for standard Spark. The optional `drop_k` path requires Spark Split kernels. If an extension is missing, turn off its switch.

## Memory and compatibility

- To update, replace the package folder and restart ComfyUI. Existing `.kadrh3` files work unchanged. Each step rereads matrices outside the GPU cache. A local SSD is recommended. Performance depends on storage speed and the OS file cache.
- [Lighthouse.json](example_workflows/Lighthouse.json) includes **Kadr H3 · Stream Qwen 32B**. In an existing graph you can replace Load CLIP with this node, select the same MiniMax H3 Qwen3-VL 32B file and reconnect the CLIP output. Qwen needs no conversion. The standard Load CLIP also works.
- `gpu_gib` limits GPU caching of adapter and compressed weights. The `storage` output reports the matrix payload size and GPU cache limit. Start at 1. If you run out of memory, try 0, then reduce the resolution or frame count.
- For a 16 GiB card try `--vram-headroom 1.5 --disable-comfy-compiler`. Windows Portable users can run `run_16gb_portable.cmd`. Headroom applies across the process. Physical 16 GiB cards remain unverified.
- For custom workflows use the [standalone loader](examples/loader.json). Connect positive to both its conditioning input and your guider. FFN chunking is built in. Use the original checkpoint for merging or export because streamed matrices are only populated during execution.

## Lighthouse benchmark

Same scene, 1472 × 832 (1.22 MP), 124 frames, two references, seed 42. Both runs used an RTX 3090 with 9.5 GiB of headroom, Pi-H3 1.5, Spark and four Euler steps. [Method and limitations](BENCHMARK.md)

| | Standard loaders | Package 0.4.0 with streamed Qwen |
|---|---:|---:|
| H3 checkpoint | 19.53 GiB | 17.10 GiB |
| Peak process RAM (RSS) | 19.21 GiB | 10.29 GiB |
| Peak process RAM during H3 sampling | 17.46 GiB | 6.68 GiB |
| Peak VRAM across the run | 13.57 GiB | 12.14 GiB |
| Peak VRAM during input preparation and Qwen | 13.53 GiB | 10.27 GiB |
| Peak VRAM during H3 sampling | 13.57 GiB | 12.14 GiB |
| Peak VRAM during decoding | 8.48 GiB | 6.05 GiB |
| H3 setup | 1.84 s | 3.94 s |
| Sampling including initialization | 108.77 s | 102.53 s |
| Whole graph including save | 165.28 s | 161.41 s |

In the [separate H3 comparison](BENCHMARK.md) with the same streaming Qwen node, standard H3 finished in 158.58 s at 19.17 GiB peak process RAM. One run per configuration is insufficient to establish a consistent speedup.

## Contributing

Issues and pull requests are welcome. For memory benchmarks include the GPU, driver, ComfyUI and PyTorch versions, frame size and count, reference count, launch flags and peak VRAM by stage. Remove private paths and media before sharing logs.

## License

[MIT](LICENSE) © 2026 Bel0g0r. This license covers the original code and documentation of this package. ComfyUI, model weights and third-party dependencies retain their own licenses.
