# Table 1: AgentX Weka Agent-Session Statistics

Computes the per-session turn count, peak context, per-turn input/extend/output length percentiles (`Mean / P50 / P90 / P99 / Max`), and overall prefix-cache hit rate over `cc-traces-weka-062126/traces.jsonl` (Section 2.2, Table 1).

## Run

```bash
source artifact/config.sh
bash artifact/table1/run.sh
```

Output is written to `$RESULTS_ROOT/table1/table1_weka_stats.md` and printed to stdout.
