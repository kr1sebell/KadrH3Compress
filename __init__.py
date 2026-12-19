from pathlib import Path
import torch
import folder_paths
import comfy.model_management as mm

from .archive import convert
from .runtime import load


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
                        "tooltip": "Compressed matrices in GPU memory. Excludes activations and VAE.",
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
            f"Compressed matrices · GPU {store.local / 2**30:.2f} GiB · RAM {store.host / 2**30:.2f} GiB",
        )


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


NODE_CLASS_MAPPINGS = {"KadrH3CompressedLoader": Loader, "KadrH3Converter": Converter}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KadrH3CompressedLoader": "Kadr H3 · Compressed Loader",
    "KadrH3Converter": "Kadr H3 · Convert Pruned INT8",
}
