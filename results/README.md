# Results

Published result tables in CSV form:

- **`table11_bitmap_ablation.csv`** — Equal-footing bitmap ablation
  (paper Table 11). For each of the ten FIMI datasets: the original
  Table 4 runtimes of Case 1 and Case 6, and the bitmap-accelerated
  reruns (preprocessing time, mining time, end-to-end total, MFI counts
  for both cases, and the resulting speedups). All measurements are
  single runs on the hardware listed in the main README; MFI itemsets
  produced by the bitmap implementations are bit-identical to the
  original implementations for all ten datasets.

Column meanings:

| Column | Meaning |
|---|---|
| `old_case1`, `old_case6` | Original Table 4 mining-phase runtimes (s) |
| `new_case1_pre/mining/total` | Bitmap Case 1: preprocessing / mining / end-to-end (s) |
| `new_case6_pre/mining/total` | Bitmap Case 6: preprocessing / mining / end-to-end (s) |
| `mfis_case1`, `mfis_case6` | Number of maximal frequent itemsets found |
| `new_speedup_total` | End-to-end speedup, bitmap Case 1 vs bitmap Case 6 |
| `new_speedup_mining` | Mining-phase speedup (blank where runtime < 1 ms) |
| `case1_improvement`, `case6_improvement` | Speedup of each bitmap version vs its original version |
