"""Lightweight GPU probe recording exact score-sorted logical top-k traces from 128K prefill.

Activated only when the environment variable `TOPK_TRACE_DIR` is set. Records all 21
independent full-indexer layers of GLM-5.2 (weights [1, 1, 4, ..., 4] summing to 78)
across 5 landmark prefix windows (8K, 16K, 32K, 64K, 128K), each spanning 2,048
consecutive queries. Top-k indices are saved in descending indexer-score order.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

# (name, start_pos, num_queries) — all windows fit inside ~131,000-token prompts
LANDMARKS: Tuple[Tuple[str, int, int], ...] = (
    ("8K", 8192, 2048),
    ("16K", 16384, 2048),
    ("32K", 32768, 2048),
    ("64K", 65536, 2048),
    ("128K", 128896, 2048),
)

FULL_LAYERS = [0, 1] + list(range(2, 78, 4))  # 21 independent full-indexer layers
LAYER_TO_IDX = {lid: i for i, lid in enumerate(FULL_LAYERS)}
LAYER_WEIGHTS = [1, 1] + [4] * 19             # sum == 78


class _TopKTraceCollector:
    def __init__(self, out_dir: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cur_tag: str | None = None
        self.buffers: Dict[str, dict] = {}

    def _read_tag(self) -> str:
        p = self.out_dir / "current_tag.txt"
        if not p.exists():
            return "SKIP"
        t = p.read_text().strip()
        return t if t else "SKIP"

    def _flush_current(self):
        if self.cur_tag is None or not self.buffers:
            return
        tag_dir = self.out_dir / self.cur_tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        n_layers = len(FULL_LAYERS)
        for name, buf in self.buffers.items():
            lm_dir = tag_dir / name
            lm_dir.mkdir(parents=True, exist_ok=True)
            np.save(lm_dir / "topk_idx.npy", buf["topk_idx"])
            filled = int(buf["filled"].sum())
            expected = n_layers * buf["num_queries"]
            meta = {
                "tag": self.cur_tag,
                "landmark": name,
                "start_pos": buf["start_pos"],
                "num_queries": buf["num_queries"],
                "k": buf["k"],
                "sorted_descending": True,
                "full_layers": FULL_LAYERS,
                "layer_weights": LAYER_WEIGHTS,
                "filled_rows": filled,
                "expected_rows": expected,
            }
            (lm_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(
                f"[TopKTrace] Saved {self.cur_tag}/{name}: "
                f"shape={buf['topk_idx'].shape} ({filled}/{expected})",
                flush=True,
            )
        self.buffers.clear()

    def _init_tag(self, tag: str, k: int):
        self._flush_current()
        self.cur_tag = tag
        self.buffers = {}
        n_layers = len(FULL_LAYERS)
        for name, start_pos, num_q in LANDMARKS:
            self.buffers[name] = {
                "start_pos": start_pos,
                "num_queries": num_q,
                "k": k,
                "topk_idx": np.full((n_layers, num_q, k), -1, dtype=np.int32),
                "filled": np.zeros((n_layers, num_q), dtype=np.bool_),
            }

    @torch.no_grad()
    def record_chunk(
        self,
        layer_id: int,
        logits: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        k: int,
    ):
        tag = self._read_tag()
        if tag in ("SKIP", "FLUSH"):
            if self.cur_tag is not None:
                self._flush_current()
                self.cur_tag = None
            return

        if tag != self.cur_tag:
            self._init_tag(tag, k)

        lidx = LAYER_TO_IDX.get(layer_id)
        if lidx is None:
            return

        ks_cpu = ks.detach().cpu().numpy()
        ke_cpu = ke.detach().cpu().numpy()
        if ks_cpu.size == 0 or np.any(ks_cpu != 0):
            return

        q_pos = ke_cpu - 1
        q_min = int(q_pos.min())
        q_max = int(q_pos.max())

        for name, start_pos, num_q in LANDMARKS:
            end_pos = start_pos + num_q
            if q_max < start_pos or q_min >= end_pos:
                continue
            buf = self.buffers[name]
            rows_all = np.nonzero((q_pos >= start_pos) & (q_pos < end_pos))[0]
            for b0 in range(0, rows_all.size, 256):
                rows = rows_all[b0 : b0 + 256]
                row_t = torch.as_tensor(rows, device=logits.device, dtype=torch.long)
                sub = logits.index_select(0, row_t)
                row_ke = ke.index_select(0, row_t)
                max_row_ke = int(row_ke.max().item())
                sub = sub[:, :max_row_ke].clone()
                col_idx = torch.arange(max_row_ke, device=logits.device).unsqueeze(0)
                sub.masked_fill_(col_idx >= row_ke.unsqueeze(1), float("-inf"))
                _, idxs = torch.topk(sub, k, dim=-1, largest=True, sorted=True)

                dst = q_pos[rows] - start_pos
                buf["topk_idx"][lidx, dst] = idxs.to(torch.int32).cpu().numpy()
                buf["filled"][lidx, dst] = True
                del sub, idxs

        if layer_id == FULL_LAYERS[-1] and self.buffers:
            if all(bool(b["filled"].all()) for b in self.buffers.values()):
                self._flush_current()
                self.cur_tag = None


_COLLECTOR: _TopKTraceCollector | None = None


def record_prefill_chunk(
    layer_id: int,
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    k: int,
):
    global _COLLECTOR
    out_dir = os.getenv("TOPK_TRACE_DIR")
    if not out_dir or logits.device.index != 0:
        return
    if _COLLECTOR is None:
        _COLLECTOR = _TopKTraceCollector(out_dir)
    _COLLECTOR.record_chunk(layer_id, logits, ks, ke, k)
