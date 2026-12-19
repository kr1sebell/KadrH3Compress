import dataclasses
import logging
import weakref
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.text_encoders.minimax
import comfy.utils
import nodes
import torch
from comfy.patcher_extension import CallbacksMP
from comfy.quant_ops import QuantizedTensor

from .archive import MATRICES, SUFFIXES, open_header, unpack_record
from .codec import Record, coding_tables


def _embed_rows(embedding, forward, input, out_dtype=None):
    if (
        embedding.weight_lowvram_function is not None
        or embedding.weight_function
        or isinstance(embedding.weight, QuantizedTensor)
    ):
        return forward(input, out_dtype=out_dtype)
    rows = embedding.host_rows(input, out_dtype=embedding.weight._model_dtype)
    return rows.to(dtype=out_dtype)


def _finish_group(owner, forward, *args, **kwargs):
    output = forward(*args, **kwargs)
    patcher = owner()
    if patcher is not None:
        torch.cuda.current_stream(patcher.load_device).synchronize()
        # Leave eager parameters in place. Only retire the dynamic weight pages.
        dynamic = patcher.loaded_size() - patcher.model.model_loaded_weight_memory
        if dynamic > 0:
            patcher.partially_unload(patcher.offload_device, dynamic)
        patcher.partially_unload_ram(patcher.loaded_ram_size())
    return output


def stream_qwen(patcher):
    if not patcher.is_dynamic() or patcher.load_device.type != "cuda":
        raise RuntimeError("Streaming Qwen requires DynamicVRAM and CUDA")
    if not isinstance(patcher.model, comfy.text_encoders.minimax.MiniMaxH3TEModel):
        raise TypeError("Select the MiniMax H3 Qwen3-VL 32B text encoder")
    base = "qwen3vl_32b.transformer.model"
    embedding = patcher.get_model_object(base + ".embed_tokens")
    patcher.add_object_patch(
        base + ".embed_tokens.forward", partial(_embed_rows, embedding, embedding.forward)
    )
    layers = patcher.get_model_object(base + ".layers")
    # The first group shares memory with the vision encoder.
    for index in range(13, len(layers) - 1, 18):
        key = f"{base}.layers.{index}.forward"
        patcher.add_object_patch(key, partial(_finish_group, weakref.ref(patcher), layers[index].forward))


@dataclasses.dataclass
class Entry:
    name: str
    offset: int
    size: int
    crc: int


class Slot:
    def __init__(self, size):
        self.buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.lut = torch.empty(32 * 4096, dtype=torch.int32, pin_memory=True)
        self.ready = None
        self.entry = None

    def read(self, path, entry, event):
        if event is not None:
            event.synchronize()
        data = memoryview(self.buffer.numpy())[: entry.size]
        with path.open("rb", buffering=0) as f:
            f.seek(entry.offset)
            if f.readinto(data) != len(data) or zlib.crc32(data) != entry.crc:
                raise zipfile.BadZipFile(entry.name)
        rec = unpack_record(entry.name, data)
        buf, ends, freq, labels, low = rec.parts
        self.lut.numpy()[:] = coding_tables(freq)[1].numpy()
        return Record(rec.shape, buf, ends, self.lut, labels, low)

    def schedule(self, pool, path, entry, event=None):
        self.entry = entry
        self.ready = pool.submit(self.read, path, entry, event)


class PackedWeights:
    def __init__(self, path, limit):
        self.path = path
        self.limit = limit
        self.records = {}
        self.names = []
        self.stream = torch.cuda.Stream()
        self.pending = None
        self.active = {}
        self.cached = {}
        self.slots = []
        self.pool = None
        self.calls = Counter()
        self.loads = Counter()
        self.local = self.stream_bytes = self.patched = 0
        self.patches = {}

    def add_record(self, model, key, z, name):
        layer = model.get_model_object(key)
        weight = layer.weight
        if weight._layout_cls != "TensorWiseINT8Layout" or layer.bias is not None:
            raise ValueError(key)
        info = z.getinfo(name)
        if (
            info.compress_type != zipfile.ZIP_STORED
            or info.compress_size != info.file_size
            or not 0 < info.file_size <= 160 << 20
        ):
            raise ValueError(name)
        with z.open(name):
            entry = Entry(name, z.fp.tell(), info.file_size, info.CRC)
        params = dataclasses.replace(weight._params, scale=weight._params.scale.cuda())
        self.records[key] = entry, params, weight._layout_cls, len(self.names)
        self.names.append(key)
        self.stream_bytes += entry.size

    def begin(self, patcher):
        self.calls.clear()
        self.loads.clear()
        self.local = 0
        self.patches = {
            key: comfy.model_patcher.LowVramPatch(key + ".weight", patcher.patches)
            for key in self.names
            if key + ".weight" in patcher.patches
        }
        self.patched = len(self.patches)
        for patch in self.patches.values():
            size = patch.memory_required()
            if self.local + size <= self.limit:
                patch.prepare(torch.empty(size, device=self.stream.device, dtype=torch.uint8), None)
                self.local += size

        self.pool = ThreadPoolExecutor(max_workers=len(SUFFIXES))
        for i in range(len(SUFFIXES)):
            group = self.names[i :: len(SUFFIXES)]
            slot = Slot(max(self.records[k][0].size for k in group))
            self.slots.append(slot)
            slot.schedule(self.pool, self.path, self.records[group[0]][0])

    def fetch(self, key, entry, index):
        if key in self.cached:
            return self.cached[key]
        slot = self.slots[index % len(self.slots)]
        if slot.entry != entry:
            slot.ready.result()
            slot.schedule(self.pool, self.path, entry)
        cpu = slot.ready.result()
        gpu = Record(cpu.shape, *(x.cuda(non_blocking=True) for x in cpu.parts))
        if self.local + gpu.size <= self.limit:
            self.cached[key] = gpu
            self.local += gpu.size

        # One pinned buffer for each projection. Queue its next use after DMA.
        for step in range(len(self.slots), len(self.names) + 1, len(self.slots)):
            following = self.names[(index + step) % len(self.names)]
            if following not in self.cached:
                slot.schedule(self.pool, self.path, self.records[following][0], self.stream.record_event())
                break
        return gpu

    def queue(self, key):
        entry, _, _, index = self.records[key]
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            rec = self.fetch(key, entry, index)
            data = rec.restore().view(torch.int8).view(rec.shape)
            self.pending = key, data, self.stream.record_event()

    def get(self, key):
        self.calls[key] += 1
        if key in self.active:
            return self.active[key]
        _, params, layout, index = self.records[key]
        if not key.endswith("mlp.fc2"):
            self.active.clear()
        if self.pending is None or self.pending[0] != key:
            self.queue(key)
        _, data, ready = self.pending
        self.pending = None
        current = torch.cuda.current_stream()
        current.wait_event(ready)
        data.record_stream(current)
        w = QuantizedTensor(data, layout, params)
        self.loads[key] += 1
        if index + 1 < len(self.names):
            self.queue(self.names[index + 1])
        if key in self.patches:
            x = self.patches[key](w.to(dtype=torch.bfloat16).dequantize())
            w = w.requantize_from_float(
                x, scale="recalculate", stochastic_rounding=comfy.utils.string_to_seed(key)
            )
        self.active[key] = w
        return w

    def release(self, patcher):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.stream.synchronize()
        self.slots.clear()
        self.cached.clear()
        self.patches.clear()
        self.active.clear()
        self.pending = None
        logging.getLogger(__name__).info("Kadr H3 %s", self.report())

    def report(self):
        return {
            "local": self.local,
            "streamed": self.stream_bytes,
            "patched": self.patched,
            "matrices": len(self.records),
            "used": len(self.calls),
            "calls": sum(self.calls.values()),
            "restored": sum(self.loads.values()),
            "counts": dict(Counter(self.loads.values())),
        }


class Projection(torch.nn.Module):
    def __init__(self, store, key):
        super().__init__()
        self.store = store
        self.key = key

    def _forward(self, x, w, b):
        return torch.nn.functional.linear(x, w, b)

    def forward(self, x):
        return self._forward(x, self.store.get(self.key), None)


class FeedForward(torch.nn.Module):
    def __init__(self, store, prefix):
        super().__init__()
        self.fc1 = Projection(store, prefix + "mlp.fc1")
        self.fc2 = Projection(store, prefix + "mlp.fc2")

    def forward(self, x):
        out = torch.empty_like(x)
        offset = 0
        for part in x.chunk(2):
            h = self.fc1(part)
            w = self.fc2.store.get(self.fc2.key)
            out[offset : offset + len(part)] = comfy.ops.linear_input_act_(h, w, None, "swiglu")
            del h
            offset += len(part)
        return out


DTYPES = {"F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16, "U8": torch.uint8}


def _auxiliary(z, key, v):
    target = torch.empty(z.getinfo(key).file_size, dtype=torch.uint8, device="cpu")
    view = memoryview(target.numpy())
    with z.open(key) as source:
        while view:
            count = source.readinto(view[: 4 << 20])
            if not count:
                raise EOFError(key)
            view = view[count:]
    return target.view(DTYPES[v["dtype"]]).view(v["shape"])


def _model(z, h):
    # Only shape/scale information is needed to resolve the adapter names.
    sd = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        keys = [key for key in h if key != "__metadata__" and key not in MATRICES]
        keys.sort(key=lambda key: z.getinfo(key).file_size, reverse=True)
        aux = {key: pool.submit(_auxiliary, z, key, h[key]) for key in keys}
        for key, v in h.items():
            if key == "__metadata__":
                continue
            if key in MATRICES:
                sd[key] = torch.zeros((), dtype=torch.int8).expand(v["shape"])
            else:
                sd[key] = aux.pop(key).result()

    model = comfy.sd.load_diffusion_model_state_dict(sd, metadata=h.get("__metadata__", {}))
    if not model.is_dynamic():
        raise RuntimeError("Requires the dynamic ComfyUI patcher")
    return model


def load(path, adapter_name, adapter_strength, gpu_gib):

    mm.unload_all_models()
    store = PackedWeights(path, int(gpu_gib * (1 << 30)))
    progress = comfy.utils.ProgressBar(50)
    with zipfile.ZipFile(path) as z:
        h, _ = open_header(z)
        model = _model(z, h)
        if adapter_strength and adapter_name != "none":
            if "Load LakonLab Adapter" not in nodes.NODE_CLASS_MAPPINGS:
                raise RuntimeError("Install ComfyUI-piFlow for this adapter")
            adapter = nodes.NODE_CLASS_MAPPINGS["Load LakonLab Adapter"]()
            model = adapter.load_adapter(model, adapter_name, adapter_strength)[0]
        for i in range(50):
            prefix = f"blocks.{i}."
            for suffix in SUFFIXES:
                name = prefix + suffix
                key = "diffusion_model." + name
                store.add_record(model, key, z, name + ".weight")
                if suffix.startswith("attn"):
                    model.add_object_patch(key, Projection(store, key))
            model.add_object_patch(
                "diffusion_model." + prefix + "mlp", FeedForward(store, "diffusion_model." + prefix)
            )
            progress.update(1)

    mm.soft_empty_cache()
    model.add_callback(CallbacksMP.ON_PRE_RUN, store.begin)
    model.add_callback(CallbacksMP.ON_CLEANUP, store.release)
    return model, store
