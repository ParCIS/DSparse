# Figures 13, 14 & 15: Component Efficiency & Multi-GPU Scalability

Reproduces Sections 9.4.2 and 9.4.3 on 1–8×H100 (`W ∈ {1, 2, 4, 8}`):

- **Figure 13** (§9.4.2): Single-layer decode sparse-attention efficiency and scalability (`L=128K`, `B ∈ {1, 8, 32}`, `GPU-Resident` / `Host-Fetch` / `DSparse`) → `glm_decode_scaling.pdf`.
- **Figure 14** (§9.4.2): Single-layer prefill sparse-attention efficiency and scalability (`L=128K`, `Extend ∈ {2K, 4K, 8K}`, `GPU-Resident` / `Host-Fetch` / `DSparse`) → `glm_prefill_scaling.pdf`.
- **Figure 15** (§9.4.3): Distributed indexer normalized latency and multi-GPU speedups (`N=64`, `L ∈ {64K..1M}`) → `glm_indexer_normalized.pdf`.

> Figures 13 and 14 reuse the 128K Top-k traces collected by `artifact/figure4_table3_figure6/run.sh collect`. Figure 15 requires no model weights or traces.

## Run

```bash
source artifact/config.sh

# Run all three scaling benchmarks (auto-builds naive_host_fetch.so) and plot Figures 13-15
bash artifact/figure13_figure14_figure15/run.sh all

# Or run individual stages: build | decode | prefill | indexer | plot
```

Outputs are written under `$RESULTS_ROOT/figure13_figure14_figure15/figures/`.
