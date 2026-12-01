# Tables 2, 4 & Figure 9: Concurrent Agentic Serving & KV Capacity

Reproduces three tightly coupled results from the SemiAnalysis AgentX (`cc-traces-weka-062126`, 82 sessions `≤ 128K`) evaluation across all 7 methods (`dsparse`, `tp`, `tp_hicache`, `dpa`, `dpa_hicache`, `hisparse`, `echo`) on both `GLM-5.2-AWQ-INT4` and `DeepSeek-V3.2-AWQ`:

- **Table 2** (§3.3): Measured per-rank and total executable KV capacities (extracted from server startup logs) and HBM footprint bounds (`table2_kv_capacity.md`).
- **Figure 9** (§9.2): Throughput vs. P90 E2E interactivity Pareto curves across concurrencies `C ∈ {1, 4, 8, 16, 32}` for `(a) GLM-5.2` and `(b) DeepSeek-V3.2` (`agentx_pareto.pdf`).
- **Table 4** (§9.2): DSparse throughput/interactivity speedups and KV-cache hit rates at `C = 32` (`table4_speedup_c32.md`).

## Run

```bash
source artifact/config.sh

# 1. Prepare the 82-session <=128K Weka trace directory
bash artifact/table2_figure9_table4/run.sh prepare

# 2. Run one method (or 'all') on an 8xH100 node (can parallelize methods across nodes)
# MODEL_TAG: glm52 | dsv32
# METHOD:    dsparse | tp | tp_hicache | dpa | dpa_hicache | hisparse | echo | all
bash artifact/table2_figure9_table4/run.sh run glm52 dsparse
bash artifact/table2_figure9_table4/run.sh run dsv32 dsparse

# Fast smoke/validation mode:
# DURATION=600 CONCURRENCIES="1 8 32" bash artifact/table2_figure9_table4/run.sh run glm52 dsparse

# 3. Check completion matrix
bash artifact/table2_figure9_table4/run.sh status glm52
bash artifact/table2_figure9_table4/run.sh status dsv32

# 4. Generate Table 2, Figure 9 (agentx_pareto.pdf), and Table 4
bash artifact/table2_figure9_table4/run.sh plot
```

Outputs are written under `$RESULTS_ROOT/table2_figure9_table4/`.
