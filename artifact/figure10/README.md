# Figure 10: Long-Context Agentic Session Serving

Reproduces Section 9.3, **Figure 10** (`glm_long_session.pdf`): replays the longest monotonic, compaction-free Weka session (`debc7f69e2c2`, 315 turns, growing up to 714K tokens) on `GLM-5.2-AWQ-INT4` (8×H100) across five serving methods (`dsparse`, `tp`, `dpa`, `hisparse`, `echo`) and plots per-turn TTFT and TPOT.

## Run

```bash
source artifact/config.sh

# 1. Export the 315-turn trace (also invoked automatically by run.sh)
bash artifact/figure10/run.sh prepare

# 2. Run all 5 methods sequentially (or specify one method: dsparse|tp|dpa|hisparse|echo)
bash artifact/figure10/run.sh all

# 3. Generate Figure 10 and per-method summary table
bash artifact/figure10/run.sh plot
```

Outputs are written under `$RESULTS_ROOT/figure10/figures/glm_long_session.{pdf,png}` and `summary_table.md`.
