# Figures 11 & 12: E2E Ablation and Latency Breakdown

Reproduces Section 9.4.1 on `GLM-5.2-AWQ-INT4` (8×H100, pure TP8 4-step staircase: `Base` → `+KV Reuse` → `+Distributed Attention` → `+Distributed Indexer`):

- **Figure 11**: Decode latency breakdown (`128K` context, `B=16` distinct non-overlapping LongBench-v2 sessions) → `glm_ablation_decode.pdf`.
- **Figure 12**: Extend-prefill latency breakdown (`128K` cached prefix + `4K` extend, `B=1`) → `glm_ablation_prefill.pdf`.

## Run

```bash
source artifact/config.sh

# Full run (prepare 32 distinct 128K prompts -> decode ablation -> prefill ablation -> plot)
bash artifact/figure11_figure12/run.sh all

# Or run individual stages:
bash artifact/figure11_figure12/run.sh prepare
bash artifact/figure11_figure12/run.sh decode
bash artifact/figure11_figure12/run.sh prefill
bash artifact/figure11_figure12/run.sh plot
```

Outputs are written under `$RESULTS_ROOT/figure11_figure12/figures/`.
