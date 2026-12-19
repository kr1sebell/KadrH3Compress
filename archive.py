"""KADR H3 v1. Private local checkpoint format for pruned ConvRot."""

import hashlib
import json
import logging
import math
import struct
import tempfile
import time
import zipfile
from pathlib import Path

import comfy.utils
import numpy as np
import torch

from .codec import Record, pack


def _header(path):
    with Path(path).open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        if length > 16 << 20:
            raise ValueError("Invalid safetensors header")
        header = json.loads(f.read(length))
    return header, 8 + length


MAGIC = b"KADR-H3-rANS-v1"
SUFFIXES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
SHAPES = dict(zip(SUFFIXES, ((21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336))))
MATRICES = {f"blocks.{i}.{k}.weight": s for i in range(50) for k, s in SHAPES.items()}


def check(header):
    if (
        header.get("adaln_t_table", {}).get("shape") != [1025, 8]
        or {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__" and v.get("dtype") == "I8"}
        != MATRICES
    ):
        raise ValueError("Expected pruned Ref2VA INT8 ConvRot, 50 blocks")

    total = 0
    for key, item in header.items():
        if key == "__metadata__":
            continue
        a, b = item["data_offsets"]
        size = {"I8": 1, "U8": 1, "F16": 2, "BF16": 2, "F32": 4}[item["dtype"]]
        if not 0 <= a <= b or b - a != math.prod(item["shape"]) * size or b - a > 512 << 20:
            raise ValueError(f"Invalid tensor size: {key}")
        if key not in MATRICES:
            total += b - a
    if total > 3 << 30:
        raise ValueError("Unexpected auxiliary tensor size")


def record(z, key):
    if z.getinfo(key).file_size > 160 << 20:
        raise ValueError(key)
    return unpack_record(key, bytearray(z.read(key)))


def unpack_record(key, data):
    shape = MATRICES[key]
    rows, width = shape
    n = rows * width
    stripe = 262144
    count = n // stripe
    labels = rows + 128 * (width // 256)
    end = len(data) - n // 4 - labels - 32 * 512 - 4 * count
    if not 0 < end <= n * 2 + count * 128:
        raise ValueError(key)
    view = memoryview(data)
    buf = torch.frombuffer(view[:end], dtype=torch.uint8)
    ends = torch.frombuffer(view[end : end + count * 4], dtype=torch.int32)
    if ends[-1].item() != end or (ends.long().diff() < 128).any() or ends[0] < 128:
        raise ValueError(key)
    offset = end + count * 4
    freq = np.frombuffer(view[offset : offset + 16384], dtype=np.uint16).reshape(32, 256)
    if (freq.sum(1) != 4096).any():
        raise ValueError(key)
    offset += 16384
    ids = torch.frombuffer(view[offset : offset + labels], dtype=torch.uint8)
    if ids[:rows].max() >= 128 or ids[rows:].max() >= 32:
        raise ValueError(key)
    low = torch.frombuffer(view[offset + labels :], dtype=torch.uint8)
    return Record(shape, buf, ends, freq, ids, low)


def open_header(z):
    if z.comment != MAGIC:
        raise ValueError("Unknown KADR checkpoint version")
    if z.getinfo("header").file_size > 16 << 20:
        raise ValueError("Invalid header")
    raw = z.read("header")
    h = json.loads(raw[8:])
    check(h)
    for key, item in h.items():
        if key != "__metadata__" and key not in MATRICES:
            a, b = item["data_offsets"]
            if z.getinfo(key).file_size != b - a:
                raise ValueError(key)
    return h, raw


def convert(path, target):
    h, start = _header(path)
    check(h)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".kadr-") as temp:
        tmp = Path(temp) / "weights.part"
        write_verified(path, h, start, tmp)
        if target.exists():
            raise FileExistsError(target)
        tmp.rename(target)


def write_verified(path, h, start, tmp):
    t = time.monotonic()
    digest = hashlib.sha256()
    keys = sorted((k for k in h if k != "__metadata__"), key=lambda k: h[k]["data_offsets"][0])
    progress = comfy.utils.ProgressBar(2 * len(keys))
    with path.open("rb") as f, zipfile.ZipFile(tmp, "x") as z:
        z.comment = MAGIC
        raw = f.read(start)
        z.writestr("header", raw)
        digest.update(raw)
        for key in keys:
            a, b = h[key]["data_offsets"]
            if f.tell() != start + a:
                raise ValueError(key)
            raw = bytearray(b - a)
            if f.readinto(raw) != len(raw):
                raise EOFError(key)
            digest.update(raw)
            if key in MATRICES:
                item = pack(torch.frombuffer(raw, dtype=torch.uint8).cuda(), MATRICES[key])
                with z.open(key, "w") as dst:
                    for part in item.parts:
                        dst.write(memoryview(np.asarray(part)).cast("B"))
                del item
            else:
                z.writestr(key, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
            del raw
            progress.update(1)
        if f.read(1):
            raise ValueError("Trailing data")
        z.writestr("source.sha256", digest.hexdigest())
    restored = hashlib.sha256()
    with zipfile.ZipFile(tmp) as z:
        _, raw = open_header(z)
        restored.update(raw)
        for key in keys:
            if key in MATRICES:
                restored.update(record(z, key).restore().cpu().numpy())
            else:
                restored.update(z.read(key))
            progress.update(1)
        if restored.hexdigest() != digest.hexdigest():
            raise ValueError("Checkpoint round trip failed")
    logging.getLogger(__name__).info(
        json.dumps(
            {
                "source": path.stat().st_size,
                "packed": tmp.stat().st_size,
                "sha256": digest.hexdigest(),
                "tensors": len(keys),
                "seconds": time.monotonic() - t,
            }
        )
    )
