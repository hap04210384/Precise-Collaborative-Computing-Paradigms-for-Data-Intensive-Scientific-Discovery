# Precise heterogeneous collaborative computing for data-intensive knowledge discovery

Source code for the paper **"Precise heterogeneous collaborative computing for
data-intensive knowledge discovery: An architecture-algorithm co-designed
paradigm"** (under submission).

## Overview

This repository implements the progressive six-case evaluation used in the
paper. Each case isolates exactly one design decision, so the performance
chain attributes every order of magnitude to its cause:

| Case | Implementation | Isolated design decision |
|---|---|---|
| 1 | Python, serial | Typical-implementation baseline |
| 2 | MATLAB, serial | Interpreted-language baseline |
| 3 | C/CUDA, serial | Compiled-language advantage |
| 4 | C/CUDA, CPU–GPU dual parallel | Parallelization |
| 5 | Case 4 + parallel stacks | Dynamic load balancing |
| 6 | Case 5 + cooperation-rate pre-calibration | Precise heterogeneous collaboration |

Case 6 is the full proposed paradigm: the RHSE (Right-Hand Side Expanding)
mining kernel runs on the GPU while CPU threads execute frequency counting
directly for a precisely calibrated fraction of tasks (the cooperation rate
α), calibrated online before mining starts.

The `bitmap-ablation/` folder contains the equal-footing ablation of the
paper (Table 11): the support-counting kernel of **both** Case 1 and Case 6
was re-implemented with vertical bitmaps, removing the transaction-scan
bottleneck equally from both sides. Even against this bitmap-accelerated
serial baseline, Case 6 retains a 45.4× end-to-end speedup (99.2× on the
mining phase alone).

## Hardware environment

All results in the paper were measured on a single consumer desktop:

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Ti (Ampere, CC 8.6, 4864 CUDA cores, 38 SMs) |
| CPU | 12th Gen Intel Core i9-12900 (16 P-cores / 24 logical) |
| IDE / toolchain | Visual Studio 2022 (v143), CUDA 12.5/12.8 |

## Repository layout

```
case1-python-serial/          Python serial baseline (Case 1)
case2-matlab-serial/          MATLAB serial baseline (Case 2)
case3-cpp-serial/             C/CUDA serial (Case 3)
case4-cpu-gpu-parallel/       CPU–GPU dual parallel (Case 4)
case5-load-balancing/         + parallel-stack load balancing (Case 5)
case6-precise-collaboration/  + cooperation-rate calibration (Case 6)
bitmap-ablation/              Equal-footing bitmap ablation (Table 11)
datasets/                     Dataset list, thresholds and download instructions
results/                      Published result tables (CSV)
LICENSE                       MIT
```

## Datasets

Ten standard FIMI benchmark datasets (Chess, Connect, Mushroom,
T10I4D100K, Retail, Accidents, Pumsb_star, Pumsb, T40I10D100K, Kosarak).
Please download them from the [FIMI repository](https://fimi.uantwerpen.be/data/)
(see `datasets/README.md` for the exact files and support thresholds). The
FIMI datasets are not redistributed here.

## Quick start

### Case 1 (Python)

```bash
cd case1-python-serial
# select dataset and threshold in main.py, then:
python main.py
```

### Case 2 (MATLAB)

Open `case2-matlab-serial/Main.m` in MATLAB and run. Dataset and threshold
are selected by editing the variables at the top of the script.

### Cases 3–6 (C/CUDA, Visual Studio 2022 + CUDA toolkit)

1. Open `OWE.vcxproj` of the desired case in Visual Studio 2022.
2. Select **Release** ×64 and build.
3. Select the dataset and support threshold in `main()` of `kernel.cu`
   (the file contains one active line and commented lines for all ten
   datasets).
4. Run the executable from a folder whose parent directory contains
   `TransactionSets\<dataset>.txt` and `ItemIndex.txt`; the reduced
   transaction file and the result file are written next to them.

### Bitmap ablation (bitmap-ablation/)

- `main_bitmap.py` — bitmap-accelerated Case 1: `python main_bitmap.py <dataset> <threshold>`
- `kernel_bitmap.cu` — bitmap-accelerated Case 6. `build.bat` compiles it
  with nvcc (VS2022 + CUDA 12.x); `run_one.bat <dataset> <threshold>` runs
  it with the same folder convention as Cases 3–6.

## Results

`results/` contains the published tables in CSV form, including the
equal-footing bitmap ablation (45.4× end-to-end speedup retained).

## Citation

If you use this code, please cite our paper:

> Y. Zhang et al., "Precise heterogeneous collaborative computing for
> data-intensive knowledge discovery: An architecture-algorithm co-designed
> paradigm," under submission.

## License

MIT License (see `LICENSE`).
