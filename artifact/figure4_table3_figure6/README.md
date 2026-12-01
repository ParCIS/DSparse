# Figures 4, 6 & Table 3: KV Reuse and Hash-Based Token Assignment

Reproduces three analyses that share the same set of 12×128K LongBench-v2 exact Top-k traces on `GLM-5.2-AWQ-INT4` (21 independent full-indexer layers weighted `[1, 1, 4, ..., 4]` to 78 attention layers):

1. **Figure 4** (§5.1): Step-wise bounded LRU decode KV cache hit rate over 400 steps across buffer capacities `2048, 4096, 6144, 8192` (`glm_decode_cache_hit_rate.pdf`).
2. **Table 3** (§5.2): Round-wise prefill KV reuse (`K_keep`, `K_copy`, `K_load`, rounds/launch, queries/round) for a 64K prefix + 2K extend across buffer capacities `4K, 8K, 12K, 16K` (`table3_prefill_reuse.md`).
3. **Figure 6** (§6.1): 8-GPU hash-based token assignment vs. contiguous splitting over 400 steps for total buffer capacities `4096` and `8192` (`glm_hash_hit_rate.pdf`).

The `baseline/sglang` branch includes the opt-in `TOPK_TRACE_DIR` probe hook, so no manual source edits are required.

## Run

```bash
source artifact/config.sh

# Step 1: Collect 12×128K Top-k traces on 8×H100 (run once; also reused by Figures 13 & 14)
bash artifact/figure4_table3_figure6/run.sh collect

# Step 2: Run all three offline analyses (or pass: figure4 | table3 | figure6)
bash artifact/figure4_table3_figure6/run.sh analyze
```

Outputs are written under `$RESULTS_ROOT/figure4_table3_figure6/results/`.
