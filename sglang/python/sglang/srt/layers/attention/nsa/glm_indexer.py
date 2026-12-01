"""Carry GLM's logical token selection, never another layer's KV values."""

from torch import nn


class SharedNSAIndexer(nn.Module):
    def __init__(self, owner_layer):
        super().__init__()
        self.owner_layer = owner_layer

    def forward(self, x, q_lora, positions, forward_batch, layer_id):
        owner, selection = getattr(forward_batch, "_echo_nsa_selection", (None, None))
        if owner != self.owner_layer:
            raise RuntimeError(
                f"GLM layer {layer_id} requires selection from {self.owner_layer}, got {owner}"
            )
        # This layer did not score/prefetch. The backend must recall from this
        # layer's host pool rather than consuming the owner's prefetch buffers.
        forward_batch._echo_nsa_prefetch_layer = None
        return selection
