"""GLM DSA configuration compatibility for ECHO's Transformers 4.x runtime."""

from copy import deepcopy

from transformers import PretrainedConfig


def indexer_owner_layers(config):
    """Resolve the checkpoint's per-layer selection owners; never rescore a shared layer."""
    count = config.num_hidden_layers
    types = getattr(config, "indexer_types", None)
    pattern = getattr(config, "index_topk_pattern", None)
    offset = getattr(config, "index_skip_topk_offset", None)
    frequency = getattr(config, "index_topk_freq", 1)
    if frequency < 1 or (offset is not None and offset < 1):
        raise ValueError("Invalid GLM indexer frequency/offset")
    if types is not None and (len(types) != count or set(types) - {"full", "shared"}):
        raise ValueError("indexer_types must specify full/shared for every GLM layer")
    if pattern is not None and (len(pattern) != count or set(pattern) - {"F", "S"}):
        raise ValueError("index_topk_pattern must specify F/S for every GLM layer")
    owners = []
    for layer in range(count):
        shared = (
            types[layer] == "shared" if types is not None else
            pattern[layer] == "S" if pattern is not None else
            max(layer - offset + 1, 0) % frequency != 0 if offset is not None else
            max(layer - 1, 0) % frequency != 0
        )
        if shared and not owners:
            raise ValueError("The first GLM layer cannot reuse a missing selection")
        owners.append(owners[-1] if shared else layer)
    return owners


def compressed_int4_to_awq_config(config, num_layers, num_experts):
    """Describe a lossless packing conversion, not a second quantization pass."""
    groups = config.get("config_groups", {})
    if config.get("format") != "pack-quantized" or len(groups) != 1:
        raise ValueError("ECHO GLM supports one pack-quantized INT4 group")
    group = next(iter(groups.values()))
    weights = group["weights"]
    if (weights.get("num_bits") != 4 or weights.get("symmetric") is not False
            or weights.get("strategy") != "group" or weights.get("type") != "int"
            or weights.get("actorder") or weights.get("dynamic")
            or group.get("input_activations") or group.get("output_activations")):
        raise ValueError("ECHO GLM requires static asymmetric group INT4 weights only")
    ignored = {name.replace(".fused_qkv_a_proj", ".fused_qkv_a_proj_with_mqa")
               for name in config.get("ignore", [])}
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        attn = prefix + ".self_attn."
        if attn + "q_a_proj" in ignored and attn + "kv_a_proj_with_mqa" in ignored:
            ignored.add(attn + "fused_qkv_a_proj_with_mqa")
        for part in ["mlp", "mlp.shared_experts"]:
            if all(f"{prefix}.{part}.{p}" in ignored for p in ["gate_proj", "up_proj"]):
                ignored.add(f"{prefix}.{part}.gate_up_proj")
        experts = [f"{prefix}.mlp.experts.{e}.{p}" for e in range(num_experts)
                   for p in ["gate_proj", "up_proj", "down_proj"]]
        excluded = [name in ignored for name in experts]
        if any(excluded) and not all(excluded):
            raise ValueError("Mixed quantization inside one fused expert layer is unsupported")
        if all(excluded):
            ignored.add(prefix + ".mlp.experts")
    return {"quant_method": "awq", "bits": 4, "group_size": weights["group_size"],
            "zero_point": True, "version": "gemm",
            "modules_to_not_convert": sorted(ignored)}


class GlmMoeDsaConfig(PretrainedConfig):
    model_type = "glm_moe_dsa"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        rope = getattr(self, "rope_parameters", None) or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("ECHO GLM currently supports default RoPE only")
        self.rope_theta = rope.get("rope_theta", getattr(self, "rope_theta", 10000))
        self.rope_scaling = getattr(self, "rope_scaling", None)
        if getattr(self, "torch_dtype", None) is None:
            self.torch_dtype = kwargs.get("dtype", "bfloat16")
        if not hasattr(self, "num_hidden_layers"):
            return  # Transformers constructs an empty config for serialization.
        self.echo_indexer_owners = indexer_owner_layers(self)
        quant = getattr(self, "quantization_config", None)
        if quant and quant.get("quant_method") == "compressed-tensors":
            self.echo_source_quantization_config = deepcopy(quant)
            self.quantization_config = compressed_int4_to_awq_config(
                quant, self.num_hidden_layers, self.n_routed_experts
            )
