# Figure 2: Indexer Latency Share (GLM-5.2)

Reproduces Section 3.2, **Figure 2** (`glm_indexer_proportion.pdf`): measures the share of DSA indexer latency on `GLM-5.2-AWQ-INT4` (SGLang TP8, `B=1`) across cached prefix lengths `16K, 32K, 64K, 128K` for a 2K-token extend prefill and a single CUDA-graphed decode step.

The `baseline/sglang` branch includes the opt-in `DSPARSE_PROFILE_INDEXER=1` profiler scope (`DSA_INDEXER_FORWARD`), so no manual source edits are required.

## Run

```bash
source artifact/config.sh

# Full run (launch SGLang TP8 -> collect CUPTI traces -> analyze & plot)
bash artifact/figure2/run.sh all

# Re-plot from existing CUPTI traces
bash artifact/figure2/run.sh plot
```

Outputs are written to `$RESULTS_ROOT/figure2/figures/glm_indexer_proportion.{pdf,png}` and `fig2_results.json`.
