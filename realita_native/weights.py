"""Memory-mapped model weights and bounded, per-block GPU residency."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

_unavailable_kernels = set()


class HostEmbedding(nn.Module):
    """Keep the frozen vocabulary on the host and transfer only requested rows."""
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.num_embeddings, self.embedding_dim = weight.shape

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self.weight).to(ids.device)


class FP8Linear(nn.Linear):
    """FP8 matmul with one activation scale per token and one weight scale per output."""
    def __init__(self, original, backends):
        super().__init__(original.in_features, original.out_features, original.bias is not None, device="meta")
        self.weight, self.bias = original.weight, original.bias
        self.register_buffer("row_scale", None, persistent=False)
        self.register_buffer("unit_scale", torch.ones(1, dtype=torch.float32), persistent=False)
        self.backends = backends

    def forward(self, x):
        key = (x.device, "FP8 matmul", x.dtype)
        if key not in _unavailable_kernels and x.dtype == torch.bfloat16:
            try:
                from .quant_kernels import quantize_rows
                activations, scales = quantize_rows(x)
                product = torch._scaled_mm(activations, self.weight.t(), self.unit_scale,
                                           self.unit_scale, out_dtype=x.dtype)
                y = (product[:len(scales)] * scales * self.row_scale.t()).to(x.dtype)
                if self.bias is not None:
                    y = y + self.bias
                self.backends.add("FP8 Tensor Core")
                return y.reshape(*x.shape[:-1], self.out_features)
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, ImportError, NotImplementedError) as exc:
                _unavailable_kernels.add(key)
                logging.getLogger(__name__).warning("FP8 matmul unavailable on %s: %s", x.device, exc)
        self.backends.add("FP8 weight-only")
        return torch.nn.functional.linear(x, self.weight.to(x.dtype) * self.row_scale.to(x.dtype), self.bias)


class Checkpoint:
    def __init__(self, directory: Path, overlay: Path | None = None, *, fast_weights=True):
        self.directory = directory
        self.fast_weights = fast_weights
        self.backends = set()
        self.packed = {}
        self.transient = {}
        self.packed_bytes = 0
        indexes = list(directory.glob("*.safetensors.index.json"))
        self.files = {}
        self.handles = {}
        if indexes:
            self.files = {key: directory / file for key, file in
                          json.loads(indexes[0].read_text("utf-8"))["weight_map"].items()}
        else:
            for file in directory.glob("*.safetensors"):
                self.files.update(dict.fromkeys(self._open(file).keys(), file))
        self.gguf = {}
        self.reader = None
        self.fp8 = overlay is not None and overlay.suffix == ".safetensors"
        if overlay and overlay.suffix == ".gguf":
            import gguf
            self.reader = gguf.GGUFReader(str(overlay), "r")
            self.gguf = {t.name: t for t in self.reader.tensors}
        elif overlay:
            self.files.update(dict.fromkeys(self._open(overlay).keys(), overlay))

    def _open(self, path):
        if path not in self.handles:
            # Windows write-copy mappings charge the full shard size against
            # system commit, even when only one tensor is used at a time.
            backend = "pread" if os.name == "nt" else "mmap"
            self.handles[path] = safe_open(str(path), framework="pt", device="cpu", backend=backend)
        return self.handles[path]

    def has_row_scale(self, key):
        return self.fp8 and key in self.files and self.files.get(key + "_scale") == self.files[key]

    def scaled_weight(self, key, device):
        handle = self._open(self.files[key])
        return (handle.get_tensor(key).to(device), handle.get_tensor(key+"_scale").to(device))

    def host_embedding(self, key, shape):
        # The published files retain the vocabulary in BF16 across precisions.
        if key in self.gguf:
            if self.gguf[key].tensor_type.name != "BF16":
                return None
        elif key not in self.files or self._open(self.files[key]).get_slice(key).get_dtype() != "BF16":
            return None
        weight = self.get(key, "cpu", torch.bfloat16)
        if weight.shape != shape:
            raise ValueError(f"{key}: expected {tuple(shape)}, got {tuple(weight.shape)}")
        return HostEmbedding(weight)

    def get(self, key, device, dtype, shape=None):
        if key in self.gguf:
            tensor = self.gguf[key]
            packed = self.packed.get(key)
            if packed is None:
                packed = self.transient.get(key)
            value = self._dequant(tensor, device, dtype, self.fast_weights, packed)
            kind = tensor.tensor_type.name
            if kind in ("Q4_0", "Q6_K", "Q8_0"):
                backend = "Torch" if kind != "Q6_K" else "GGUF CPU"
                if self.fast_weights and torch.device(device).type == "cuda" and (
                    torch.device(device), kind, dtype
                ) not in _unavailable_kernels and os.getenv("REALITA_TRITON", "1") != "0":
                    backend = "Triton"
                self.backends.add(backend)
            # GGUF has four axes. The video VAE stores 3D convolutions with
            # the final two kernel axes folded into one contiguous dimension.
            if shape is not None and len(shape) == 5 and value.shape == (*shape[:3], shape[3]*shape[4]):
                return value.reshape(shape)
            return value
        if key not in self.files:
            raise KeyError(f"{self.directory.name}: checkpoint has no tensor {key}")
        handle = self._open(self.files[key])
        value = handle.get_tensor(key).to(device=device, dtype=dtype)
        scale_key = key + "_scale"
        if key.endswith(".weight") and self.files.get(scale_key) == self.files[key]:
            scale = handle.get_tensor(scale_key).to(device=device, dtype=dtype)
            value = value * scale
        return value

    def cache_quantized(self, entries, device, budget):
        for _, _, key, _ in entries:
            tensor = self.gguf.get(key)
            if tensor is None or tensor.tensor_type.name not in ("Q4_0", "Q8_0", "Q6_K"):
                continue
            size = tensor.data.nbytes
            if self.packed_bytes + size <= budget:
                self.packed[key] = torch.from_numpy(np.asarray(tensor.data)).to(device)
                self.packed_bytes += size

    @staticmethod
    def _dequant(tensor, device, dtype, fast_weights=True, packed=None):
        import gguf
        kind = tensor.tensor_type.name
        shape = tuple(int(v) for v in reversed(tensor.shape))
        raw = packed if packed is not None else torch.from_numpy(np.asarray(tensor.data))
        if kind == "BF16":
            return raw.view(torch.bfloat16).reshape(shape).to(device, dtype)
        if kind in ("F16", "F32"):
            return raw.reshape(shape).to(device, dtype)
        accelerator = torch.device(device)
        kernel = (accelerator, kind, dtype)
        if (fast_weights and accelerator.type == "cuda" and kind in ("Q4_0", "Q6_K", "Q8_0")
                and kernel not in _unavailable_kernels and os.getenv("REALITA_TRITON", "1") != "0"):
            try:
                from .quant_kernels import decode
                return decode(raw, shape, accelerator, dtype, kind)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:
                _unavailable_kernels.add(kernel)
                logging.getLogger(__name__).info("Using standard dequantization for %s: %s", kind, exc)
        if kind in ("Q4_0", "Q8_0"):
            stride = 18 if kind == "Q4_0" else 34
            blocks = raw.view(torch.uint8).reshape(-1, stride).to(device)
            scales = blocks[:, :2].contiguous().view(torch.float16).to(dtype)
            values = blocks[:, 2:]
            if kind == "Q4_0":
                values = torch.cat((values & 15, values >> 4), dim=1).to(dtype) - 8
            else:
                values = values.view(torch.int8).to(dtype)
            return (values * scales).reshape(shape)
        array = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        return torch.from_numpy(array).reshape(shape).to(device, dtype)


class BlockPlacement:
    """Keep only the current block on the accelerator unless explicitly budgeted."""

    def __init__(self, model, source, groups, device, dtype, prefix="", keep_bytes=0,
                 before_load=None, fp8_gemm=False, external_usage=0):
        self.source = source
        self.device = device
        self.dtype = dtype
        self.before_load = before_load
        self.hooks = []
        self.blocks = []
        self.resident_bytes = 0
        self.prefetch = None
        if fp8_gemm and source.fp8 and torch.cuda.get_device_capability(device) >= (8, 9):
            for name, module in list(model.named_modules()):
                if type(module) is not nn.Linear or not source.has_row_scale(prefix + name + ".weight"):
                    continue
                if name.startswith("language_model.layers.") or (
                        name.startswith("transformer_blocks.") and (".attn." in name or ".ff." in name)):
                    model.set_submodule(name, FP8Linear(module, source.backends))
        parameters = list(model.named_parameters())
        grouped = {name: [] for name in groups}
        deepest_first = sorted(groups, key=len, reverse=True)
        static = []
        for name, original in parameters:
            parent, _, field = name.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            entry = (owner, field, prefix + name, original.shape)
            group = next((g for g in deepest_first if name.startswith(g + ".")), None)
            if group and source.fast_weights and original.numel() * dtype.itemsize <= 256 * 1024:
                group = None
            (grouped[group] if group else static).append(entry)
        for module in model.modules():
            for name, buf in module.named_buffers(recurse=False):
                if buf.device.type == "meta":
                    raise ValueError(f"Uninitialized model buffer: {name}")
                module._buffers[name] = buf.to(device)
        self._load(static)
        if device is not None and torch.device(device).type == "cuda" and keep_bytes != 0:
            free, total = torch.cuda.mem_get_info(device)
            available = max(0, free - external_usage - min(8 * 2**30, total // 3))
            keep_bytes = available if keep_bytes is None else min(keep_bytes, available)
        keep_bytes = keep_bytes or 0
        compressed_budget = keep_bytes if source.gguf and source.fast_weights else 0
        if compressed_budget:
            expanded = sum(shape.numel() * dtype.itemsize for group, entries in grouped.items()
                           if not group.endswith("adaln_proj.linear") for _, _, _, shape in entries)
            if expanded <= keep_bytes:
                compressed_budget = 0
        if compressed_budget:
            keep_bytes = 0
        offloaded = []
        for group, entries in grouped.items():
            if self.before_load:
                self.before_load()
            if compressed_budget and not group.endswith("adaln_proj.linear"):
                source.cache_quantized(entries, device, compressed_budget)
            size = sum(shape.numel() for _, _, _, shape in entries) * dtype.itemsize
            if keep_bytes >= size and not group.endswith("adaln_proj.linear"):
                self._load(entries)
                self.resident_bytes += sum(module._parameters[name].nbytes for module, name, _, _ in entries)
                keep_bytes -= size
                continue
            self.blocks.append(entries)
            self._release(entries)
            module = model.get_submodule(group)
            if group.startswith("transformer_blocks.") and not group.endswith("adaln_proj.linear"):
                offloaded.append((group, entries))
            self.hooks.append(module.register_forward_pre_hook(
                lambda _module, _args, items=entries, label=group: self._load_block(label, items)))
            self.hooks.append(module.register_forward_hook(
                lambda _module, _args, _out, items=entries: self._release(items),
                always_call=True))
        if (offloaded and source.gguf and source.fast_weights and torch.device(device).type == "cuda"
                and os.getenv("REALITA_PREFETCH", "1") != "0" and torch.cuda.mem_get_info(device)[0] >= 2 * 2**30):
            from .prefetch import BlockPrefetch
            self.prefetch = BlockPrefetch(source, offloaded, device)

    def _load_block(self, group, entries):
        if self.prefetch and group.startswith("transformer_blocks.") and not group.endswith("adaln_proj.linear"):
            self.source.transient = self.prefetch.begin(group)
        try:
            self._load(entries)
        finally:
            self.source.transient.clear()

    def _load(self, entries):
        if self.before_load:
            self.before_load()
        for module, name, key, shape in entries:
            if isinstance(module, FP8Linear) and name == "weight":
                weight, module.row_scale = self.source.scaled_weight(key, self.device)
            else:
                weight = self.source.get(key, self.device, self.dtype, shape)
            if weight.shape != shape:
                raise ValueError(f"{key}: expected {tuple(shape)}, got {tuple(weight.shape)}")
            module._parameters[name] = nn.Parameter(weight, requires_grad=False)

    def _release(self, entries):
        for module, name, _, shape in entries:
            if isinstance(module, FP8Linear) and name == "weight":
                module.row_scale = None
            module._parameters[name] = nn.Parameter(
                torch.empty(shape, device="meta", dtype=self.dtype), requires_grad=False)

    def close(self):
        if self.prefetch:
            self.prefetch.close()
            self.prefetch = None
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.blocks.clear()
        self.source.packed.clear()
        self.source.gguf.clear()
        self.source.handles.clear()
        self.source.reader = None


def find_quantized(root: Path, precision: str, component: str):
    if precision == "BF16":
        return None
    if precision == "FP8":
        directory = root.parent / "SenseNova-Realita-V1.0-FP8"
        filename = f"realita_{component}_fp8.safetensors"
    else:
        directory = root.parent / "SenseNova-Realita-V1.0-GGUF" / component
        label = {"dit": "DiT", "text_encoder": "TextEncoder", "video_vae": "VideoVAE"}[component]
        filename = f"SenseNova-Realita-V1.0-{label}-{precision}.gguf"
    for location in (directory / filename, root / filename, root / component / filename):
        if location.is_file():
            return location
    raise FileNotFoundError(f"缺少 {precision} 权重：{directory / filename}")
