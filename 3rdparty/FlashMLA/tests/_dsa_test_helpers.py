"""Test-only helpers decoupled from the removed FlashMLA benchmark package."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch

from dsa_cache.errors import raise_for_status
from dsa_cache.host import publish_host_ready_batch, stage_fresh_kv_to_host_batch
from dsa_cache.layout import (
    BYTES_PER_TOKEN,
    D_QK,
    D_V,
    H_Q,
    PAGE_SIZE,
    PREFILL_ROUND_ROWS,
    TOPK,
)
from dsa_cache.state import DecodeCacheView, DSAHostView
from dsa_cache.workspace import PrefillWorkspace
from tests.quant import FP8KVCacheLayout, quantize_k_cache

DEFAULT_DECODE_CAPACITY = 2_560


class HostKV:
    """Pinned Host KV buffer helper for unit tests."""

    def __init__(
        self,
        s_kv: int,
        pin: bool = True,
        bytes_per_token: int = BYTES_PER_TOKEN,
    ) -> None:
        self.s_kv = s_kv
        self.bytes_per_token = bytes_per_token
        self.buf = torch.empty(
            (s_kv, bytes_per_token), dtype=torch.uint8, pin_memory=pin
        )

    @property
    def nbytes(self) -> int:
        return self.buf.numel()

    def copy_from_packed_(self, packed_gpu: torch.Tensor) -> HostKV:
        n_blocks, page, h_kv, bytes_per_token = packed_gpu.shape
        if page != PAGE_SIZE or h_kv != 1:
            raise ValueError("packed KV must have page size 64 and one KV head")
        if bytes_per_token != self.bytes_per_token:
            raise ValueError("packed KV row size does not match HostKV")
        n_tokens = n_blocks * page
        if n_tokens < self.s_kv:
            raise ValueError("packed KV does not contain enough rows")
        self.buf.copy_(
            packed_gpu.view(n_tokens, bytes_per_token)[: self.s_kv],
            non_blocking=False,
        )
        return self


def random_packed_kv(
    s_kv: int,
    device: torch.device | str,
    seed: int = 0,
    chunk_blocks: int = 512,
) -> torch.Tensor:
    """Generate packed FP8 KV through the production quantization path."""
    device = torch.device(device)
    n_blocks = (s_kv + PAGE_SIZE - 1) // PAGE_SIZE
    generator = torch.Generator(device=device).manual_seed(seed)
    output = None
    for lo in range(0, n_blocks, chunk_blocks):
        hi = min(lo + chunk_blocks, n_blocks)
        bf16 = torch.randn(
            (hi - lo, PAGE_SIZE, 1, D_QK),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        packed = quantize_k_cache(bf16, FP8KVCacheLayout.V32_FP8Sparse).view(torch.uint8)
        if output is None:
            output = torch.empty(
                (n_blocks, PAGE_SIZE, 1, packed.shape[-1]),
                dtype=torch.uint8,
                device=device,
            )
        output[lo:hi].copy_(packed)
    assert output is not None
    return output


class ResidentAttention:
    """Full-resident sparse MLA reference for ragged Prefill tests."""

    def __init__(self, packed_kv: torch.Tensor, lengths: list[int]) -> None:
        from flash_mla import get_mla_metadata

        self.requests = None
        self.padded_rows = 0
        if len(lengths) > 1:
            self.requests = torch.repeat_interleave(
                torch.arange(len(lengths), dtype=torch.int32, device=packed_kv.device),
                torch.tensor(lengths, dtype=torch.int32, device=packed_kv.device),
                output_size=sum(lengths),
            )
            self.padded_rows = packed_kv.size(0) * packed_kv.size(1)
            packed_kv = packed_kv.repeat(len(lengths), 1, 1, 1).contiguous()
        self.kv = packed_kv
        self.metadata = get_mla_metadata()[0]

    def __call__(self, q: torch.Tensor, logical_topk: torch.Tensor):
        from flash_mla import flash_mla_with_kvcache

        if self.requests is not None:
            logical_topk = torch.where(
                logical_topk >= 0,
                logical_topk + self.requests[:, None, None] * self.padded_rows,
                logical_topk,
            ).contiguous()
        return flash_mla_with_kvcache(
            q,
            self.kv,
            None,
            None,
            D_V,
            self.metadata,
            None,
            D_QK**-0.5,
            False,
            True,
            logical_topk,
            None,
            None,
            None,
            None,
        )


@dataclasses.dataclass(frozen=True)
class HarnessTransition:
    epochs: torch.Tensor
    status: torch.Tensor

    def raise_for_error(self) -> HarnessTransition:
        raise_for_status(self.status)
        return self


@dataclasses.dataclass
class DSACacheHarness:
    """Test-only owner for Host and persistent Decode state."""

    host: DSAHostView
    decode: DecodeCacheView
    producer_events: tuple[torch.cuda.Event, ...] = dataclasses.field(
        default_factory=tuple, repr=False
    )
    completion_events: tuple[torch.cuda.Event, ...] = dataclasses.field(
        default_factory=tuple, repr=False
    )
    write_status: torch.Tensor | None = dataclasses.field(default=None, repr=False)
    _pending_tickets: dict[tuple[int, int], HostWriteTicket] = dataclasses.field(
        default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        if self.host.max_requests != self.decode.max_requests:
            raise ValueError("Host and Decode request dimensions differ")
        if self.host.num_layers != self.decode.num_layers:
            raise ValueError("Host and Decode layer dimensions differ")
        if len(self.producer_events) != self.host.max_requests:
            raise ValueError("producer event count must match max_requests")
        if len(self.completion_events) != self.host.max_requests:
            raise ValueError("completion event count must match max_requests")
        if self.write_status is None or (
            self.write_status.dtype != torch.int32
            or not self.write_status.is_cuda
            or not self.write_status.is_contiguous()
            or self.write_status.shape != (self.host.max_requests,)
            or self.write_status.device != self.host.request_epoch.device
        ):
            raise ValueError("write_status must be CUDA int32 [max_requests]")

    @classmethod
    def create(
        cls,
        physical_slots: torch.Tensor,
        host_locs: torch.Tensor,
        *,
        num_layers: int,
        max_context: int,
    ) -> DSACacheHarness:
        if physical_slots.ndim != 2 or physical_slots.size(1) < 2:
            raise ValueError("physical_slots must be [requests, decode_capacity + 1]")
        requests, physical_width = physical_slots.shape
        capacity = physical_width - 1
        if capacity <= 0 or capacity % PAGE_SIZE:
            raise ValueError("decode capacity must be a positive multiple of 64")
        options = {"dtype": torch.int32, "device": physical_slots.device}
        host = DSAHostView(
            host_locs=host_locs,
            host_ready_lens=torch.zeros((num_layers, requests), **options),
            request_epoch=torch.zeros(requests, **options),
            max_context=max_context,
        )
        decode = DecodeCacheView(
            cache_tokens=torch.full((num_layers, requests, capacity), -1, **options),
            lru_slots=torch.arange(
                capacity, dtype=torch.int16, device=physical_slots.device
            )
            .view(1, 1, capacity)
            .expand(num_layers, requests, -1)
            .clone(),
            physical_slots=physical_slots,
        )
        return cls(
            host=host,
            decode=decode,
            producer_events=tuple(torch.cuda.Event() for _ in range(requests)),
            completion_events=tuple(torch.cuda.Event() for _ in range(requests)),
            write_status=torch.empty(requests, **options),
        )

    @property
    def max_requests(self) -> int:
        return self.host.max_requests

    @property
    def num_layers(self) -> int:
        return self.host.num_layers

    def acquire(
        self, request_indices: torch.Tensor, initial_host_ready_lens: torch.Tensor
    ) -> HarnessTransition:
        return self._transition(
            "acquire", request_indices, initial_host_ready_lens, None
        )

    def reset(
        self, request_indices: torch.Tensor, expected_epochs: torch.Tensor
    ) -> HarnessTransition:
        return self._transition("reset", request_indices, None, expected_epochs)

    def release(
        self, request_indices: torch.Tensor, expected_epochs: torch.Tensor
    ) -> HarnessTransition:
        for ticket in tuple(self._pending_tickets.values()):
            ticket.wait()
        return self._transition("release", request_indices, None, expected_epochs)

    @torch.inference_mode()
    def _transition(
        self,
        op: str,
        request_indices: torch.Tensor,
        initial_ready: torch.Tensor | None,
        expected_epochs: torch.Tensor | None,
    ) -> HarnessTransition:
        device = self.host.request_epoch.device
        if (
            request_indices.dtype != torch.int32
            or not request_indices.is_cuda
            or not request_indices.is_contiguous()
            or request_indices.ndim != 1
            or request_indices.device != device
        ):
            raise ValueError("request_indices must be CUDA int32 [n]")
        n = request_indices.numel()
        if op == "acquire":
            if initial_ready is None or (
                initial_ready.dtype != torch.int32
                or not initial_ready.is_cuda
                or not initial_ready.is_contiguous()
                or initial_ready.shape != (n, self.num_layers)
            ):
                raise ValueError(
                    "initial_host_ready_lens must be CUDA int32 [n, layers]"
                )
        elif expected_epochs is None or (
            expected_epochs.dtype != torch.int32
            or not expected_epochs.is_cuda
            or not expected_epochs.is_contiguous()
            or expected_epochs.shape != (n,)
        ):
            raise ValueError("expected_epochs must be CUDA int32 [n]")

        requests = request_indices.cpu().tolist()
        ready = None if initial_ready is None else initial_ready.cpu().tolist()
        expected = None if expected_epochs is None else expected_epochs.cpu().tolist()
        epochs = self.host.request_epoch.cpu().tolist()
        statuses = [0] * n
        next_epochs = [0] * n
        for active, request in enumerate(requests):
            if not 0 <= request < self.max_requests:
                statuses[active] = 1
            elif requests.count(request) != 1:
                statuses[active] = 2
            elif op == "acquire" and epochs[request] > 0:
                statuses[active] = 3
            elif op != "acquire" and epochs[request] <= 0:
                statuses[active] = 4
            elif op != "acquire" and expected[active] != epochs[request]:
                statuses[active] = 5
            elif op == "acquire" and any(
                value < 0 or value > self.host.max_context for value in ready[active]
            ):
                statuses[active] = 7
            if statuses[active]:
                continue
            self.decode.cache_tokens[:, request].fill_(-1)
            self.decode.lru_slots[:, request].copy_(
                torch.arange(
                    self.decode.capacity,
                    dtype=torch.int16,
                    device=device,
                ).view(1, self.decode.capacity)
            )
            if op == "acquire":
                self.host.host_ready_lens[:, request].copy_(
                    torch.tensor(ready[active], dtype=torch.int32, device=device)
                )
                next_epoch = -epochs[request] + 1
            elif op == "reset":
                self.host.host_ready_lens[:, request].zero_()
                next_epoch = epochs[request] + 1
            else:
                self.host.host_ready_lens[:, request].zero_()
                next_epoch = -epochs[request]
            self.host.request_epoch[request] = next_epoch
            next_epochs[active] = next_epoch
        return HarnessTransition(
            torch.tensor(next_epochs, dtype=torch.int32, device=device),
            torch.tensor(statuses, dtype=torch.int32, device=device),
        )

    def wait_pending(
        self,
        request_index: int,
        layer_id: int | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        target = torch.cuda.current_stream() if stream is None else stream
        for (request, layer), ticket in tuple(self._pending_tickets.items()):
            if request == request_index and (layer_id is None or layer == layer_id):
                target.wait_event(ticket.completion_event)


@dataclasses.dataclass
class HostWriteTicket:
    completion_event: torch.cuda.Event
    status: torch.Tensor
    fresh_kv: torch.Tensor
    host_pool: torch.Tensor
    harness: DSACacheHarness
    request_index: int
    layer_id: int

    def wait(self, stream: torch.cuda.Stream | None = None) -> HostWriteTicket:
        (torch.cuda.current_stream() if stream is None else stream).wait_event(
            self.completion_event
        )
        return self

    def synchronize(self) -> HostWriteTicket:
        self.completion_event.synchronize()
        raise_for_status(self.status)
        key = (self.request_index, self.layer_id)
        if self.harness._pending_tickets.get(key) is self:
            del self.harness._pending_tickets[key]
        return self


@torch.inference_mode()
def enqueue_prefill_write_through(
    harness: DSACacheHarness,
    fresh_kv: torch.Tensor,
    host_pool: torch.Tensor,
    *,
    request_index: int,
    layer_id: int,
    expected_epoch: int,
    fresh_begin: int,
    backup_stream: torch.cuda.Stream,
) -> HostWriteTicket:
    harness.wait_pending(request_index, layer_id)
    event_index = request_index % harness.max_requests
    status = harness.write_status[event_index : event_index + 1]
    producer = harness.producer_events[event_index]
    producer.record(torch.cuda.current_stream())
    completion = harness.completion_events[event_index]
    backup_stream.wait_event(producer)
    with torch.cuda.stream(backup_stream):
        request_indices = torch.tensor(
            [request_index], dtype=torch.int32, device=fresh_kv.device
        )
        expected_epochs = torch.tensor(
            [expected_epoch], dtype=torch.int32, device=fresh_kv.device
        )
        prefix_lens = torch.tensor(
            [fresh_begin], dtype=torch.int32, device=fresh_kv.device
        )
        final_kv_lens = torch.tensor(
            [fresh_begin + fresh_kv.size(0)],
            dtype=torch.int32,
            device=fresh_kv.device,
        )
        cu_seqlens_q = torch.tensor(
            [0, fresh_kv.size(0)], dtype=torch.int32, device=fresh_kv.device
        )
        stage_fresh_kv_to_host_batch(
            harness.host,
            fresh_kv,
            host_pool,
            status,
            request_indices,
            expected_epochs,
            prefix_lens,
            final_kv_lens,
            cu_seqlens_q,
            request_indices,
            expected_epochs,
            final_kv_lens,
            layer_id=layer_id,
        )
        publish_host_ready_batch(
            harness.host,
            status,
            request_indices,
            final_kv_lens,
            layer_id=layer_id,
        )
        fresh_kv.record_stream(backup_stream)
        completion.record(backup_stream)
    ticket = HostWriteTicket(
        completion, status, fresh_kv, host_pool, harness, request_index, layer_id
    )
    harness._pending_tickets[(request_index, layer_id)] = ticket
    return ticket


@dataclasses.dataclass
class Fixture:
    harness: DSACacheHarness
    prefill_workspace: PrefillWorkspace
    requests: torch.Tensor
    epochs: torch.Tensor
    device_pool: torch.Tensor
    host_pool: HostKV


def make_fixture(
    packed_kv: torch.Tensor,
    *,
    batch: int,
    s_kv: int,
    total_q_rows: int,
    max_rounds: int,
    device: torch.device,
    decode_capacity: int = DEFAULT_DECODE_CAPACITY,
    topk: int = TOPK,
    initial_host_ready: int | Sequence[int] | None = None,
    workspace_max_context: int | None = None,
) -> Fixture:
    max_context = s_kv if workspace_max_context is None else workspace_max_context
    if not s_kv <= max_context:
        raise ValueError("s_kv must fit workspace_max_context")
    generator = torch.Generator(device=device).manual_seed(20260807 + batch * 31)
    physical_width = decode_capacity + 1
    pool_rows = ((batch * physical_width + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    physical = (
        torch.randperm(
            pool_rows, dtype=torch.int64, device=device, generator=generator
        )[: batch * physical_width]
        .reshape(batch, physical_width)
        .to(torch.int32)
    )
    host_locs = torch.full((batch, max_context), -1, dtype=torch.int64, device=device)
    host_locs[:, :s_kv] = (
        torch.arange(s_kv, dtype=torch.int64, device=device)[None]
        + torch.arange(batch, dtype=torch.int64, device=device)[:, None] * s_kv
    )
    logical_rows = packed_kv.view(-1, BYTES_PER_TOKEN)[:s_kv]
    host_pool = HostKV(batch * s_kv)
    host_pool.buf.copy_(logical_rows.repeat(batch, 1))
    harness = DSACacheHarness.create(
        physical, host_locs, num_layers=1, max_context=max_context
    )
    rounds = max(
        1,
        max_rounds
        or (max(total_q_rows, 1) + PREFILL_ROUND_ROWS - 1) // PREFILL_ROUND_ROWS,
    )
    prefill_workspace = PrefillWorkspace.allocate(
        device=device,
        max_context=max_context,
        max_active_requests=batch,
        max_q_rows=max(total_q_rows, 1),
        max_rounds=rounds,
    )
    requests = torch.arange(batch, dtype=torch.int32, device=device)
    ready = s_kv if initial_host_ready is None else initial_host_ready
    if isinstance(ready, int):
        ready_rows = torch.full((batch, 1), ready, dtype=torch.int32, device=device)
    else:
        if len(ready) != batch or any(value < 0 or value > s_kv for value in ready):
            raise ValueError(
                "initial_host_ready must provide one valid length per request"
            )
        ready_rows = torch.tensor(ready, dtype=torch.int32, device=device).view(
            batch, 1
        )
    transition = harness.acquire(requests, ready_rows).raise_for_error()
    return Fixture(
        harness=harness,
        prefill_workspace=prefill_workspace,
        requests=requests,
        epochs=transition.epochs,
        device_pool=torch.empty(
            (pool_rows, BYTES_PER_TOKEN), dtype=torch.uint8, device=device
        ),
        host_pool=host_pool,
    )


@dataclasses.dataclass
class TestEnvironment:
    packed: torch.Tensor
    packed_rows: torch.Tensor
    fixture: Fixture


def make_test_environment(
    *,
    device: torch.device,
    s_kv: int,
    batch: int,
    decode_capacity: int,
    seed: int,
    initial_host_ready: int | None = None,
    max_q_rows: int = 8,
    max_rounds: int = 1,
    topk: int = TOPK,
    workspace_max_context: int | None = None,
) -> TestEnvironment:
    packed = random_packed_kv(s_kv, device, seed=seed)
    fixture = make_fixture(
        packed,
        batch=batch,
        s_kv=s_kv,
        total_q_rows=max_q_rows,
        max_rounds=max_rounds,
        device=device,
        decode_capacity=decode_capacity,
        topk=topk,
        initial_host_ready=initial_host_ready,
        workspace_max_context=workspace_max_context,
    )
    return TestEnvironment(packed, packed.view(-1, BYTES_PER_TOKEN)[:s_kv], fixture)


def make_q(
    rows: int, device: torch.device, seed: int, q_heads: int = H_Q
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        (rows, 1, q_heads, D_QK),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )


def synthetic_logical_topk(
    rows: int,
    *,
    topk: int,
    modulus: int,
    row_stride: int,
    offset: int = 0,
    device: torch.device,
) -> torch.Tensor:
    token = torch.arange(topk, dtype=torch.int32, device=device)
    row_offset = torch.arange(rows, dtype=torch.int32, device=device) * row_stride
    return ((token[None] + row_offset[:, None] + offset) % modulus)[
        :, None
    ].contiguous()


def resident_attention(
    q: torch.Tensor, packed: torch.Tensor, logical_topk: torch.Tensor
):
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    return flash_mla_with_kvcache(
        q,
        packed,
        None,
        None,
        D_V,
        get_mla_metadata()[0],
        None,
        D_QK**-0.5,
        False,
        True,
        logical_topk,
        None,
        None,
        None,
        None,
    )


__all__ = [
    "DEFAULT_DECODE_CAPACITY",
    "DSACacheHarness",
    "Fixture",
    "HarnessTransition",
    "HostKV",
    "HostWriteTicket",
    "ResidentAttention",
    "TestEnvironment",
    "enqueue_prefill_write_through",
    "make_fixture",
    "make_q",
    "make_test_environment",
    "random_packed_kv",
    "resident_attention",
    "synthetic_logical_topk",
]
