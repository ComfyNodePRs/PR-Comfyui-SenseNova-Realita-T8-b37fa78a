"""Overlap reads of contiguous GGUF block weights with the preceding CUDA block."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class BlockPrefetch:
    def __init__(self, checkpoint, groups, device):
        self.device = device
        self.reader = checkpoint.reader
        self.spans = {}
        for group, entries in groups:
            tensors = [checkpoint.gguf[key] for _, _, key, _ in entries if key in checkpoint.gguf
                       and key not in checkpoint.packed and checkpoint.gguf[key].tensor_type.name in
                       ("Q4_0", "Q6_K", "Q8_0")]
            if not tensors:
                continue
            start = min(t.data_offset for t in tensors)
            end = max(t.data_offset + t.data.nbytes for t in tensors)
            if end-start > min(512 * 2**20, 1.08 * sum(t.data.nbytes for t in tensors)):
                continue
            self.spans[group] = (start, end, [(t.name, t.data_offset-start, t.data.nbytes) for t in tensors])
        order = [name for name, _ in groups]
        self.following = dict(zip(order, order[1:]))
        self.stream = torch.cuda.Stream(device=device)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Realita weight upload")
        self.pending = None
        self.disabled = False
        self.used_bytes = 0

    def _upload(self, name):
        start, end, _ = self.spans[name]
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            data = torch.from_numpy(np.asarray(self.reader.data[start:end])).to(self.device, non_blocking=True)
            ready = self.stream.record_event()
        return data, ready

    def begin(self, group):
        views = {}
        if self.pending:
            expected, work = self.pending
            self.pending = None
            try:
                data, ready = work.result()
            except torch.OutOfMemoryError:
                # Prefetch is optional. The regular single-block load uses less memory.
                self.disabled = True
            else:
                if expected == group:
                    self.used_bytes += data.nbytes
                    consumer = torch.cuda.current_stream(self.device)
                    consumer.wait_event(ready)
                    data.record_stream(consumer)
                    views = {key: data.narrow(0, offset, size) for key, offset, size in self.spans[group][2]}
        following = self.following.get(group)
        if not self.disabled and following in self.spans:
            self.pending = following, self.worker.submit(self._upload, following)
        return views

    def close(self):
        self.worker.shutdown(wait=True)
        self.stream.synchronize()
        self.pending = None
        self.reader = None
