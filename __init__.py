from pathlib import Path

import comfy.model_management as mm
import comfy.samplers
import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.nodes_custom_sampler import BasicScheduler
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
from PIL import Image

from .archive import convert
from .runtime import load, stream_qwen


def choices():
    return sorted(
        {
            str(file.relative_to(root))
            for root in map(Path, folder_paths.get_folder_paths("diffusion_models"))
            for file in root.rglob("*.kadrh3")
            if file.is_file()
        }
    )


def resolve(name, suffix):
    if not name.endswith(suffix) or Path(name).anchor or ".." in Path(name).parts:
        raise ValueError("Invalid weight extension")
    path = Path(folder_paths.get_full_path_or_raise("diffusion_models", name)).resolve()
    if not any(
        path.is_relative_to(Path(root).resolve())
        for root in folder_paths.get_folder_paths("diffusion_models")
    ):
        raise ValueError("File outside diffusion_models")
    return path


def device():
    d = mm.get_torch_device()
    if d.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(d)[0] < 8:
        raise RuntimeError("Kadr H3 requires NVIDIA CUDA, Ampere or newer")
    return torch.cuda.device(d)


class QwenLoader:
    CATEGORY = "Kadr/H3"
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    DESCRIPTION = "Stream the MiniMax H3 Qwen3-VL 32B text encoder in groups of layers on CUDA."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_name": (folder_paths.get_filename_list("text_encoders"),)}}

    def load_clip(self, clip_name):
        clip = nodes.CLIPLoader().load_clip(clip_name, "minimax")[0]
        stream_qwen(clip.patcher)
        return (clip,)


class Loader:
    CATEGORY = "Kadr/H3"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "storage")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "archive": (choices(),),
                "gpu_gib": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 16.0,
                        "step": 0.25,
                        "tooltip": "GPU cache for adapter and compressed weights. Excludes activations and VAE.",
                    },
                ),
                "adapter_name": (["none"] + folder_paths.get_filename_list("loras"),),
                "adapter_strength": ("FLOAT", {"default": 1.0, "step": 0.05}),
            },
            "optional": {
                "conditioning": (
                    "CONDITIONING",
                    {"tooltip": "Connect positive conditioning to finish Qwen before loading H3."},
                )
            },
        }

    def run(self, archive, gpu_gib, adapter_name, adapter_strength, conditioning=None):
        with device():
            model, store = load(resolve(archive, ".kadrh3"), adapter_name, adapter_strength, gpu_gib)
        return (
            model,
            f"Matrix stream {store.stream_bytes / 2**30:.2f} GiB · GPU cache limit {store.limit / 2**30:.2f} GiB",
        )


class QuickLoader:
    CATEGORY = "Kadr/H3"
    RETURN_TYPES = ("MODEL", "SAMPLER", "SIGMAS", "STRING")
    RETURN_NAMES = ("model", "sampler", "sigmas", "storage")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        schema = Loader.INPUT_TYPES()
        inputs = schema["required"]
        inputs.pop("adapter_strength")
        inputs["use_pi_h3"] = ("BOOLEAN", {"default": False, "tooltip": "Pi-H3 1.5, Euler, 4 steps"})
        inputs["use_spark"] = ("BOOLEAN", {"default": False, "tooltip": "Requires ComfyUI-Spark-H3"})
        inputs["spark_path"] = (["none", "drop_k"], {"tooltip": "none = standard Spark. drop_k requires split kernels."})
        return schema

    def run(self, archive, gpu_gib, adapter_name, use_pi_h3, use_spark, spark_path, conditioning=None):
        registry = nodes.NODE_CLASS_MAPPINGS
        if use_pi_h3:
            if adapter_name == "none":
                raise ValueError("Select the Pi-H3 1.5 four-step adapter or disable use_pi_h3.")
            if "pi-Flow Scheduler" not in registry or "Load LakonLab Adapter" not in registry:
                raise RuntimeError("Install ComfyUI-piFlow or disable use_pi_h3.")
        if use_spark:
            major, minor = torch.cuda.get_device_capability(mm.get_torch_device())
            name = f"MiniMaxH3SparkAttentionSM{major}{minor}"
            if name not in registry:
                raise RuntimeError(f"Install ComfyUI-Spark-H3 with {name} or disable use_spark.")
        with device():
            model, info = Loader().run(archive, gpu_gib, adapter_name if use_pi_h3 else "none", 1.0, conditioning)
            model = MiniMaxH3SigmaShift.execute(model, 12.0, 3.0).result[0]
            steps = 4 if use_pi_h3 else 20
            if use_spark:
                model = registry[name]().patch(
                    model, mode="speed", steps=steps, warmup_mode="warmup_ratio",
                    warmup_ratio=0.0, warmup_steps=4, topk_ratio=0.3, dense_layers=0,
                    min_tokens=12288, strict=True, producer_chunk=8192, chunk_path=spark_path,
                )[0]
            if use_pi_h3:
                sigmas = registry["pi-Flow Scheduler"]().get_sigmas(model, steps, 0.0, 1.0, 0.5)[0]
            else:
                sigmas = BasicScheduler.execute(model, "simple", steps, 1.0).result[0]
        sampler = comfy.samplers.sampler_object("euler" if use_pi_h3 else "res_multistep")
        return model, sampler, sigmas, info


class Converter:
    CATEGORY = "Kadr/H3"
    RETURN_TYPES = ("STRING",)
    OUTPUT_NODE = True
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": (
                    [
                        f
                        for f in folder_paths.get_filename_list("diffusion_models")
                        if f.endswith(".safetensors")
                    ],
                )
            }
        }

    def run(self, source):
        path = resolve(source, ".safetensors")
        target = path.with_suffix(".kadrh3")
        with device():
            convert(path, target)
        return {"ui": {"text": [target.name]}, "result": (target.name,)}


class LighthouseReference:
    CATEGORY = "Kadr/H3/examples"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"reference": (["keeper", "pier"],)}}

    def run(self, reference):
        filename = {"keeper": "keeper.png", "pier": "pier.png"}[reference]
        path = Path(__file__).parent / "examples" / "lighthouse" / filename
        with Image.open(path) as source:
            image = torch.from_numpy(np.array(source.convert("RGB"))).float().div_(255).unsqueeze(0)
        preview = nodes.PreviewImage().save_images(image)
        return {"ui": preview["ui"], "result": (image,)}


NODE_CLASS_MAPPINGS = {
    "KadrH3QwenLoader": QwenLoader,
    "KadrH3LighthouseReference": LighthouseReference,
    "KadrH3QuickLoader": QuickLoader,
    "KadrH3CompressedLoader": Loader,
    "KadrH3Converter": Converter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KadrH3QwenLoader": "Kadr H3 · Stream Qwen 32B",
    "KadrH3LighthouseReference": "Kadr H3 · Lighthouse Reference",
    "KadrH3QuickLoader": "Kadr H3 · Ref2VA (Pi-H3 / Spark)",
    "KadrH3CompressedLoader": "Kadr H3 · Compressed Loader",
    "KadrH3Converter": "Kadr H3 · Convert Pruned INT8",
}
