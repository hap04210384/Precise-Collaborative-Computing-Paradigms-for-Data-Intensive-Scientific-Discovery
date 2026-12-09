# Precise Heterogeneous Collaborative Computing for Data-Intensive Knowledge Discovery

Code for the paper: *Precise heterogeneous collaborative computing for data-intensive knowledge discovery:
An architecture-algorithm co-designed paradigm* (Yalong Zhang et al.).

This repository contains the **Generation-2 (bitmap-era)** implementation of a six-case computing ladder for
maximal frequent itemset (MFI) mining on CPU–GPU platforms. Every reported number in the paper is produced by a
**single deterministic run** of the code in this repository at the thresholds listed below.

## The six-case ladder

| Case | Directory | Description |
|---|---|---|
| C1 | `case1-python-serial/` | Python single-thread baseline on the vertical-bitmap representation |
| C2 | `case2-matlab-serial/` | MATLAB single-thread baseline (same bitmap representation) |
| C3 | `case3-cpp-serial/` | Single-threaded C++/CUDA build, same AND/popcount counting kernel |
| C4 | `case4-cpu-gpu-parallel/` | CPU multi-thread expansion + GPU batched counting |
| C5 | `case5-load-balancing/` | C4 + shared-stack dynamic load balancing |
| C6 | `case6-precise-collaboration/` | C5 + double-buffered level-batched pipeline; measured-optimum cooperation configuration (alpha = 100% under the bitmap architecture; override via `argv[3]`) |

The ladder isolates one design decision per rung: implementation discipline (C1–C3), heterogeneity (C3→C4),
load balancing (C4→C5), and calibrated pipelining (C5→C6).

## Key design points (Generation-2)

- **Vertical bitmap representation** — each surviving item is one bitmap of N′ bits; support counting is a
  bitwise-AND + popcount, bandwidth-bound and branch-free on both CPU and GPU.
- **Level-batched breadth-first GPU queries** — candidates are accumulated into batches (B = 8192) and counted
  by a single kernel per batch, amortizing launch and transfer overhead.
- **Double-buffered pipeline** — page-locked host buffers overlap CPU tree expansion with GPU batch counting.
- **Measured cooperation calibration** — the optimal CPU/GPU split is measured, not assumed. Under the bitmap
  batch architecture the measured optimum is GPU-exclusive counting on all ten benchmarks (see
  `results/alpha_basin_20261209.json`); the released C6 uses a zero-cost rule selecting this optimum, with an
  argv override retained for reproducing the forced-alpha ablation (Fig. 5 of the paper).

## Datasets and thresholds

The ten FIMI benchmarks are **not** redistributed here (see `datasets/README.md` for exact sources and
preprocessing). Runs use the support thresholds below (the paper's Table 3):

| Dataset | Threshold | Dataset | Threshold |
|---|---|---|---|
| Chess | 0.62 | Pumsb_Star | 0.325 |
| Connect | 0.82 | Pumsb | 0.74 |
| Mushroom | 0.15 | T40I10D100K | 0.015 |
| T10I4D100K | 0.010 | Kosarak | 0.0026 |
| Retail | 0.0013 | Accidents | 0.27 |

## Running

- **C1**: `python main_bitmap.py <dataset.txt> <threshold>`
- **C2**: `run_one.bat <dataset.txt> <threshold>` (MATLAB, writes `ml_log.txt`)
- **C3–C5**: build with `build.bat` (MSVC + CUDA, **Release** mode), then `run_one.bat <dataset.txt> <threshold>`
- **C6**: build with `build.bat`, then `OWE_bitmap.exe <dataset.txt> <threshold> [alpha-override]`

All programs print `CPUTimePre`, `CPUTime`, and `totalCPUTime` (= preprocessing + mining) plus
`MaximalPopulationSize`. All six cases output identical MFI sets on every dataset.

## Results

`results/` holds the machine-readable records behind the paper's tables:

- `final_campaign.json` — all six cases × ten datasets, single run (Table 12 / Fig. 2)
- `table3_data.json` — reduced dimensions, traversed nodes, MFI counts (Table 3)
- `alpha_basin_20261209.json` — forced-alpha ablation on Accidents (Fig. 5)
- `repeatability_20261209.json` — ten consecutive end-to-end runs per dataset (Table 10)
- `table_final_data.json` — column totals and speedups

## Protocol

Single executions only; no median or best-of-n selection. Preprocessing (including the one-time page-locked
workspace allocation in C6) is counted in every reported total. The Generation-1 (diffset, per-node query)
implementation, retained for the representation-dependent collaboration analysis in Supplementary S1, is
archived separately.

## License

MIT (see `LICENSE`).
