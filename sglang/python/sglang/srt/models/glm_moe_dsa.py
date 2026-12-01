"""Basic GLM-5.2 support using ECHO's original DeepSeek/NSA execution path."""

from sglang.srt.layers.quantization.glm_int4_packing import (
    convert_glm_expert_weight,
    convert_glm_weight,
    tag_glm_expert_weight_marlin,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM
from sglang.srt.server_args import get_global_server_args


class GlmMoeDsaForCausalLM(DeepseekV2ForCausalLM):
    def __init__(self, config, quant_config=None, prefix=""):
        args = get_global_server_args()
        if args.pp_size != 1 or args.speculative_algorithm is not None:
            raise ValueError("Basic ECHO GLM support requires PP=1 and MTP disabled")
        if args.dtype not in {"auto", "bfloat16"} or args.kv_cache_dtype not in {"auto", "fp8_e4m3"}:
            raise ValueError("ECHO GLM requires BF16 activations and auto or fp8_e4m3 KV")
        if hasattr(config, "echo_source_quantization_config") and (
            quant_config is None or quant_config.get_name() not in {"moe_wna16", "awq_marlin"}
        ):
            raise ValueError("Use --quantization moe_wna16 or awq_marlin for compressed INT4 GLM in ECHO")
        self._echo_use_awq_marlin = (
            quant_config is not None and quant_config.get_name() == "awq_marlin"
        )
        super().__init__(config, quant_config, prefix)

    def determine_num_fused_shared_experts(self):
        # The checkpoint has BF16 shared experts beside INT4 routed experts.
        self.num_fused_shared_experts = 0
        get_global_server_args().disable_shared_experts_fusion = True

    def load_weights(self, weights, is_nextn=False):
        if is_nextn:
            raise ValueError("GLM MTP is not part of the basic ECHO adapter")
        if not hasattr(self.config, "echo_source_quantization_config"):
            return super().load_weights(weights)

        expert_fn = (
            tag_glm_expert_weight_marlin
            if self._echo_use_awq_marlin
            else convert_glm_expert_weight
        )

        def converted_weights():
            for name, value in weights:
                if name.startswith("model.layers.") and int(name.split(".")[2]) >= self.config.num_hidden_layers:
                    continue
                converted = (expert_fn if ".mlp.experts." in name else convert_glm_weight)(name, value)
                if converted is not None:
                    yield converted

        super().load_weights(converted_weights())


EntryClass = GlmMoeDsaForCausalLM
