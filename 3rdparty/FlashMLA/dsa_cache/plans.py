from __future__ import annotations

import dataclasses

import torch

from .errors import raise_for_status
from .state import DSAHostView
from .workspace import PrefillWorkspace


@dataclasses.dataclass(frozen=True)
class PrefillPlan:
    physical_indices: torch.Tensor
    execution_round_offsets: torch.Tensor
    execution_row_ids: torch.Tensor
    actual_rounds: torch.Tensor
    kv_prepare_descriptors: torch.Tensor
    round_kv_prepare_counts: torch.Tensor
    status: torch.Tensor
    host: DSAHostView
    workspace: PrefillWorkspace
    request_indices: torch.Tensor
    layer_id: int
    fresh_kv: torch.Tensor
    workspace_generation: int

    @property
    def total_q_rows(self) -> int:
        return self.physical_indices.size(0)

    def raise_if_stale(self) -> "PrefillPlan":
        """Fail when the workspace was replanned after this plan was made."""
        if self.workspace._plan_generation != self.workspace_generation:
            raise RuntimeError("workspace was reused before this plan executed")
        return self


@dataclasses.dataclass(frozen=True)
class PrefillResult:
    out: torch.Tensor
    lse: torch.Tensor
    status: torch.Tensor

    def raise_for_error(self) -> "PrefillResult":
        raise_for_status(self.status)
        return self


__all__ = [
    "PrefillPlan",
    "PrefillResult",
]
