"""Node-shared `/dev/shm` Host KV backing store with two-phase CUDA UVA registration."""

from __future__ import annotations

import logging
import mmap
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from sglang.srt.layers.attention.dsa.dsa_constants import (
    BYTES_PER_TOKEN,
    HOST_REGISTER_FALLBACK_CHUNK_BYTES,
)

logger = logging.getLogger(__name__)

# Cap rank-0 parallel page pre-fault threads to avoid tmpfs XArray lock contention.
_HOST_KV_POPULATE_MAX_THREADS = 16


def _populate_shared_mapping_pages(mapping_tensor: torch.Tensor) -> None:
    """Touch one byte per OS page in parallel to allocate backing tmpfs pages."""

    nbytes = mapping_tensor.numel()
    if nbytes == 0:
        return
    stride = mmap.PAGESIZE
    n_pages = (nbytes + stride - 1) // stride
    max_threads = min(_HOST_KV_POPULATE_MAX_THREADS, os.cpu_count() or 1)
    n_threads = min(max_threads, max(1, n_pages // 256))
    if n_threads <= 1:
        mapping_tensor[::stride].zero_()
        return

    pages_per_thread = (n_pages + n_threads - 1) // n_threads
    errors: list[BaseException] = []

    def _touch_range(worker_idx: int) -> None:
        try:
            page_begin = worker_idx * pages_per_thread
            page_end = min(n_pages, page_begin + pages_per_thread)
            if page_begin < page_end:
                mapping_tensor[
                    page_begin * stride : page_end * stride : stride
                ].zero_()
        except BaseException as exc:  # pragma: no cover - defensive propagation
            errors.append(exc)

    threads = [
        threading.Thread(target=_touch_range, args=(idx,)) for idx in range(n_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


class SharedRegisteredHostKV:
    """One immediately-unlinked `/dev/shm` mmap, UVA-registered by every local rank."""

    def __init__(
        self,
        rows: int,
        *,
        group: dist.ProcessGroup,
        ops: Any,
        prefix: str = "sglang-dsa-kv",
    ) -> None:
        rank = dist.get_rank(group)
        self.rank = rank
        path_value = [f"/dev/shm/{prefix}-{uuid.uuid4().hex}.kv" if rank == 0 else None]
        dist.broadcast_object_list(path_value, group_src=0, group=group)
        self.path = Path(path_value[0])
        self.rows = rows
        self._group = group
        self._ops = ops
        self._fd = -1
        self._mapping: mmap.mmap | None = None
        self._mapping_tensor: torch.Tensor | None = None
        self.tensor: torch.Tensor | None = None
        self._registered_tensors: list[torch.Tensor] = []
        self.device_pointer: int | None = None
        self._closed = False
        size = rows * BYTES_PER_TOKEN
        self.size_bytes = size
        self.mapping_size_bytes = (
            (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        )

        mapping_started = time.perf_counter()
        if rank == 0:
            try:
                self._fd = os.open(
                    self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600
                )
                os.ftruncate(self._fd, self.mapping_size_bytes)
                self._mapping = mmap.mmap(
                    self._fd,
                    self.mapping_size_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                self._mapping_tensor = torch.frombuffer(
                    self._mapping, dtype=torch.uint8, count=self.mapping_size_bytes
                )
                # Pre-fault all backing tmpfs pages on rank 0 in parallel so
                # remaining ranks avoid 8-way MAP_POPULATE lock contention on
                # the single /dev/shm inode.
                _populate_shared_mapping_pages(self._mapping_tensor)
            except Exception:
                self._close_local()
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                raise
        dist.barrier(group)

        if rank != 0:
            self._fd = os.open(self.path, os.O_RDWR)
            self._mapping = mmap.mmap(
                self._fd,
                self.mapping_size_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self._mapping_tensor = torch.frombuffer(
                self._mapping, dtype=torch.uint8, count=self.mapping_size_bytes
            )
        self.tensor = self._mapping_tensor[:size].view(rows, BYTES_PER_TOKEN)
        stat = os.fstat(self._fd)
        self.identity = (stat.st_dev, stat.st_ino, stat.st_size)

        # Every rank has the inode open and mapped now, so the directory entry
        # is no longer needed. Unlink before CUDA registration: if pinning a
        # large mapping fails, an aborted launch must not leave a large file.
        dist.barrier(group)
        if rank == 0:
            self.path.unlink()
        dist.barrier(group)

        logger.info(
            "DSA Host KV populated mapping ready: %.2f s, %.2f GiB, %d rows",
            time.perf_counter() - mapping_started,
            size / (1 << 30),
            rows,
        )
        self.register()

    def register(self) -> None:
        """Register this rank's local view in two synchronized phases."""

        if self._closed or self.tensor is None:
            raise RuntimeError("cannot register a closed DSA Host KV mapping")
        if self.device_pointer is not None or self._registered_tensors:
            raise RuntimeError("DSA Host KV mapping is already registered")

        started = time.perf_counter()
        logger.info(
            "DSA Host KV full-map registration begin: %.2f GiB",
            self.size_bytes / (1 << 30),
        )
        flat = self._mapping_tensor
        mode = "full"
        registered_count = 1
        full_error = None
        try:
            try:
                self._ops.dsa_dist_register_host_memory(flat)
            except Exception as error:
                full_error = error
            else:
                self._registered_tensors.append(flat)
                base_pointer = int(self._ops.dsa_dist_host_device_pointer(flat))

            # A failed rank must not start thousands of fallback registrations
            # while another rank is still registering the full mapping.
            dist.barrier(self._group)
            if full_error is not None:
                mode = "fallback-32MiB"
                registered_count = (
                    flat.numel() + HOST_REGISTER_FALLBACK_CHUNK_BYTES - 1
                ) // HOST_REGISTER_FALLBACK_CHUNK_BYTES
                logger.warning(
                    "DSA Host KV full-map registration failed on rank %d; "
                    "retrying with %d 32 MiB chunks: %s",
                    self.rank,
                    registered_count,
                    full_error,
                )
                base_pointer = self._register_fallback_chunks(flat)
            dist.barrier(self._group)
            self.device_pointer = base_pointer
        except Exception:
            self._close_local()
            raise
        logger.info(
            "DSA Host KV registration end: %.2f s, %.2f GiB, mode=%s, "
            "registered_ranges=%d",
            time.perf_counter() - started,
            self.size_bytes / (1 << 30),
            mode,
            registered_count,
        )

    def _register_fallback_chunks(self, flat: torch.Tensor) -> int:
        base_pointer = None
        for begin in range(0, flat.numel(), HOST_REGISTER_FALLBACK_CHUNK_BYTES):
            chunk = flat.narrow(
                0,
                begin,
                min(
                    HOST_REGISTER_FALLBACK_CHUNK_BYTES,
                    flat.numel() - begin,
                ),
            )
            try:
                self._ops.dsa_dist_register_host_memory(chunk)
            except Exception as error:
                raise RuntimeError(
                    "DSA Host KV 32 MiB fallback registration failed "
                    f"on rank {self.rank} at byte offset {begin} of {flat.numel()} "
                    f"with range size {chunk.numel()}"
                ) from error
            self._registered_tensors.append(chunk)
            chunk_pointer = int(self._ops.dsa_dist_host_device_pointer(chunk))
            if base_pointer is None:
                base_pointer = chunk_pointer
            elif chunk_pointer != base_pointer + begin:
                raise RuntimeError(
                    "DSA Host KV fallback registration did not produce contiguous UVA"
                )
        if base_pointer is None:
            raise RuntimeError("DSA Host KV fallback registration produced no ranges")
        return base_pointer

    def _close_local(self) -> None:
        if self._closed:
            return
        for chunk in reversed(self._registered_tensors):
            self._ops.dsa_dist_unregister_host_memory(chunk)
        self._registered_tensors.clear()
        self.device_pointer = None
        self.tensor = None
        self._mapping_tensor = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        self._closed = True

    def close(self) -> None:
        self._close_local()


__all__ = [
    "HOST_REGISTER_FALLBACK_CHUNK_BYTES",
    "SharedRegisteredHostKV",
    "_populate_shared_mapping_pages",
]
