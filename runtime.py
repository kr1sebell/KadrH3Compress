import dataclasses
import logging
import zipfile
from collections import Counter

import torch
import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.quant_ops import QuantizedTensor
from comfy.patcher_extension import CallbacksMP
import nodes

from .archive import MATRICES, SUFFIXES, open_header, record
from .codec import Record, coding_tables


class PinnedRecord:
    def __init__(self, shape, parts, staging):
        self.staging = staging
        self.shape = shape
        self.layout = [(x.nbytes, x.dtype, x.shape) for x in parts]
        self.size = sum(x.nbytes for x in parts)
        self.buffer = torch.empty(self.size, dtype=torch.uint8, pin_memory=False)
        offset = 0
        for x in parts:
            self.buffer[offset : offset + x.nbytes].copy_(x.view(torch.uint8).flatten())
            offset += x.nbytes

    def resident(self):
        data = self.staging.upload(self.buffer)
        parts = []
        offset = 0
        for size, dtype, shape in self.layout:
            parts.append(data[offset : offset + size].view(dtype).view(shape))
            offset += size
        lut, ends, labels, low, buf = parts
        return Record(self.shape, buf, ends, lut, labels, low)

    def restore(self):
        return self.resident().restore()


def prepare(record, staging):
    buf, ends, freq, labels, low = record.parts
    lut = coding_tables(freq)[1]
    return PinnedRecord(record.shape, (lut, ends, labels, low, buf), staging)


class Weights:
    def __init__(self):
        self.records = {}
        self.names = []
        self.stream = torch.cuda.Stream()
        self.pending = None
        self.active = {}
        self.calls = Counter()
        self.loads = Counter()
        self.local = self.host = self.patched = 0

    def queue(self, key):
        rec, params, layout, _ = self.records[key]
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            data = rec.restore().view(torch.int8).view(rec.shape)
            self.pending = key, data, self.stream.record_event()

    def get(self, key):
        self.calls[key] += 1
        if key in self.active:
            return self.active[key]
        rec, params, layout, index = self.records[key]
        if not key.endswith("mlp.fc2"):
            self.active.clear()
        if self.pending is None or self.pending[0] != key:
            self.queue(key)
        _, data, ready = self.pending
        self.pending = None
        current = torch.cuda.current_stream()
        current.wait_event(ready)
        data.record_stream(current)
        self.active[key] = QuantizedTensor(data, layout, params)
        self.loads[key] += 1
        if index + 1 < len(self.names):
            self.queue(self.names[index + 1])
        return self.active[key]

    def begin(self, patcher):
        self.calls.clear()
        self.loads.clear()
        self.patches = {
            key: comfy.model_patcher.LowVramPatch(key + ".weight", patcher.patches)
            for key in self.names
            if key + ".weight" in patcher.patches
        }
        self.patched = len(self.patches)

    def release(self, patcher):
        self.patches.clear()
        self.active.clear()
        self.pending = None
        self.staging.slots = [None, None]
        logging.info("Kadr H3 %s", self.report())

    def report(self):
        return dict(
            local=self.local,
            host=self.host,
            patched=self.patched,
            matrices=len(self.records),
            used=len(self.calls),
            calls=sum(self.calls.values()),
            restored=sum(self.loads.values()),
            counts=dict(Counter(self.loads.values())),
        )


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


class Staging:
    def __init__(self):
        self.slots = [None, None]
        self.index = 0

    def upload(self, cpu):
        i = self.index
        self.index = 1 - i
        if self.slots[i] is None:
            buf = torch.empty(160 << 20, dtype=torch.uint8, pin_memory=True)
        else:
            buf, event = self.slots[i]
            event.synchronize()
        src = buf[: cpu.numel()]
        src.copy_(cpu)
        gpu = src.cuda(non_blocking=True)
        self.slots[i] = buf, torch.cuda.current_stream().record_event()
        return gpu


class PackedWeights(Weights):
    def __init__(self):
        super().__init__()
        self.patches = {}
        self.staging = Staging()

    def add_record(self, model, key, rec):
        layer = model.get_model_object(key)
        weight = layer.weight
        if weight._layout_cls != "TensorWiseINT8Layout" or layer.bias is not None:
            raise ValueError(key)
        if self.local + rec.size < self.limit:
            rec = rec.resident()
            self.local += rec.size
        else:
            rec = prepare(rec, self.staging)
            self.host += rec.size
        self.records[key] = (
            rec,
            dataclasses.replace(weight._params, scale=weight._params.scale.cuda()),
            weight._layout_cls,
            len(self.names),
        )
        self.names.append(key)
        if key + ".weight" in model.patches:
            self.patches[key] = comfy.model_patcher.LowVramPatch(key + ".weight", model.patches)
            self.patched += 1

    def get(self, key):
        hit = key in self.active
        w = super().get(key)
        if not hit and key in self.patches:
            x = self.patches[key](w.to(dtype=torch.bfloat16).dequantize())
            self.active[key] = w.requantize_from_float(
                x, scale="recalculate", stochastic_rounding=comfy.utils.string_to_seed(key)
            )
        return self.active[key]


def _model(z, h):
    # Only shape/scale information is needed to resolve the adapter names.
    sd = {}
    for key, v in h.items():
        if key == "__metadata__":
            continue
        if key in MATRICES:
            sd[key] = torch.zeros((), dtype=torch.int8).expand(v["shape"])
        else:
            sd[key] = torch.frombuffer(bytearray(z.read(key)), dtype=DTYPES[v["dtype"]]).view(v["shape"])
    model = comfy.sd.load_diffusion_model_state_dict(sd, metadata=h.get("__metadata__", {}))
    if not model.is_dynamic():
        raise RuntimeError("Requires the dynamic ComfyUI patcher")
    return model


def load(path, adapter_name, adapter_strength, gpu_gib):

    mm.unload_all_models()
    mm.soft_empty_cache()
    store = PackedWeights()
    store.limit = int(gpu_gib * (1 << 30))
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
                store.add_record(model, key, record(z, name + ".weight"))
                if suffix.startswith("attn"):
                    model.add_object_patch(key, Projection(store, key))
            model.add_object_patch(
                "diffusion_model." + prefix + "mlp", FeedForward(store, "diffusion_model." + prefix)
            )
            progress.update(1)

    torch.cuda.synchronize()
    mm.soft_empty_cache()
    model.add_callback(CallbacksMP.ON_PRE_RUN, store.begin)
    model.add_callback(CallbacksMP.ON_CLEANUP, store.release)
    return model, store
