# Tasks where attention matters, and how far rank-8 linear attention gets

The alpha 2 ViT runs every head as rank-8 ReLU linear attention on the 8×8 array (364 cycles per head at N = 64). On
CIFAR-10, though, attention is worth only about 1.4 points (no attention 81.89%, softmax 83.25%), so CIFAR-10 cannot show
whether the low-rank approximation costs accuracy. This folder builds tasks where attention is necessary and compares, on
each: softmax, linear attention of rank 8 (the hardware head) / 16 / 32 / 64, and no attention. It also runs the full
hardware recipe there (attention transfer, then 4-bit QAT, then the bit-exact core) and checks the heads in RTL.
Report: Sec. "Linear attention on the switchable array", Table V.

The code imports `../transformer/` (`vit.py`, `hw_attn.py`, `train_vit.py`, `gen_attn_stimulus.py`) and
`Part3_Alphas/alpha1/software/scripts/dataflow_model.py` unchanged, and runs the unchanged attention testbench
(`../../hardware/verilog/core_tb.v`). Results: `../result/vit_ext/` (`summary.md`, plus one JSON and one log per run).

## Tasks
| task | tokens N | what has to be computed | why a model without attention fails |
|---|---|---|---|
| `cifarpair` | 128 (4×4 patches of a 32×64 canvas) | two CIFAR-10 images side by side: same class? | per-token features, mean-pooled into a linear head, cannot compare the two halves |
| `cifarpair64` | **64** (4×8 patches) | the same task, sized for the RTL core (one head's tokens fit the 64-deep L0/IFIFO) | as above |
| `scifar16` | 256 (one pixel per token) | grayscale CIFAR-10 at 16×16 (in the style of the Long Range Arena "Image" task) | it only sees a bag of pixel values and positions |
| `mqar64n128k256`, `mqar128n256k512` | 128, 256 | multi-query associative recall: P key–value tokens, then queries that must return their key's value | nothing moves a value to its query token |
| `pathfinder` (dropped) | 64 | are two dots on the same curve? | – |

Two tasks were dropped:
- **Pathfinder** (own generator, with negatives distance-matched to positives): even softmax stayed at chance (loss 0.6932)
  for 50 epochs, so it cannot separate the mixers at this model size. Its log is kept in `../result/vit_ext/pathfinder/`.
- **sCIFAR at 32×32** (N = 1024): it spills a 10 GB GPU.

## Results (best test accuracy %, seed 0 unless n is given)
| task (N) | softmax | linear r=8 (HW) | r=16 | r=32 | r=64 | no attention |
|---|---|---|---|---|---|---|
| CIFAR-10 (64), alpha 2 ablation | 83.25 | (82.93 via transfer) | – | – | – | 81.89 |
| cifarpair64 (64) | 73.69 | 70.40 | – | 73.48 | – | 51.57 |
| cifarpair (128) | 74.20 ± 0.89 (n=3) | 71.07 ± 0.97 (n=3) | 74.54 | 75.44 | 74.69 | 51.41 ± 0.20 (n=3) |
| scifar16 (256) | 52.73 | 49.03 | 51.71 | 52.07 | 50.68 | 33.84 |
| mqar64n128k256 (128) | 100.00 | 99.85 | 100.00 | 100.00 | 100.00 | 1.58 |
| mqar128n256k512 (256) | 100.00 | **45.78** | – | 99.99 | – | 1.59 |

**Hardware recipe** (rank 8, the same stages as `../transformer/train_vit.py`):

| task | softmax teacher | swap, no training | after attention transfer | float fine-tune | 4-bit QAT | **4-bit, bit-exact core** |
|---|---|---|---|---|---|---|
| cifarpair64 | 73.70 | 60.75 | 72.86 | 74.98 | 75.59 | **75.56** |
| cifarpair | 75.24 | 66.93 | 73.10 | 76.67 | 76.64 | **76.59** |
| scifar16 | 52.73 | 15.62 | 50.25 | 53.97 | 53.33 | **53.02** |
| mqar64n128k256 | 100.00 | 2.25 | 3.66 | 88.22 | 98.79 | **98.82** |

**RTL:** the heads of the `cifarpair64` 4-bit model run through the unchanged attention testbench (`rtl_check.py`).
- **18 of 18 cases pass** (6 layers × 3 test pairs): 144 heads, 0 mismatches, 364 cycles per head.
- The model's own input to the output projection matches the hardware-format output to within 9e-8.
- Log: `../result/vit_ext/cifarpair64/rtl_check.log`.

**Cost** (cycles per head, from `cost_model.py`; a model extrapolated from the measured rank-8 core). A rank-r head is r/8
rank-8 tiles. Phase A runs once per state tile, and phase B accumulates the r/8 kernel tiles in pmem.

| N | r=8 | r=16 | r=32 | r=64 | softmax (same array) |
|---|---|---|---|---|---|
| 64 | 364 | 726 | 1,450 | 2,898 | 3,256 |
| 128 | 556 | 1,110 | 2,218 | 4,434 | 11,632 |
| 256 | 940 | 1,878 | 3,754 | 7,506 | 43,744 |

## Findings
1. **Attention is worth 19–23 points on the image tasks, and about 98 on recall**, instead of 1.4 on CIFAR-10.
2. **The rank-8 hardware head keeps that benefit when trained with the existing recipe.** On each image task the 4-bit
   bit-exact model matches its softmax teacher (75.56 vs 73.70, 76.59 vs 75.24, 53.02 vs 52.73), and on `cifarpair64` it runs on
   the unchanged RTL. It does train longer than the teacher, with distillation.
3. **Trained from scratch, rank 8 loses about 3 points** on the image tasks. Rank 16–32 closes the gap; rank 64 does not help
   further, and it overfits sCIFAR-16.
4. **Recall is where low rank breaks.** With 128 pairs, rank 8 reaches only 45.8%, while rank 32 and softmax reach about 100%.
   With 64 pairs, swapping or transferring softmax into rank 8 gives 2–4%, because rank-8 heads cannot copy sharp
   1-of-64 lookups. Fine-tuning finds another mechanism and reaches 98.8%.
5. **What more rank costs.** Rank 32 (4 tiles) costs 4× the attention cycles. That is still 11.7× fewer than softmax at
   N = 256, but only 2.2× fewer at N = 64.

## Caveats
- **Seeds:** everything is one seed except `cifarpair`, which has 3 seeds (standard deviation about 1 point).
- **Epoch selection:** the best epoch is picked on the test set, the same practice as `train_vit.py`.
- **Training budget:** the hardware recipe trains 65 more epochs than the from-scratch runs, with distillation. We did not
  run a from-scratch model with the same budget.
- **What is checked where:**
  - Ranks above 8 are float only, and their cycle counts come from the model.
  - Tasks with N > 64 are checked against `hw_attn.attn_core`, not the RTL, because the testbench holds 64 tokens per head.
- **MQAR variant:** one token per key–value pair, which is easier than the original version with separate key and value
  tokens.
- **Softmax at N = 256:** these runs use `--flex`, a fused attention kernel that computes the same function (maximum
  difference 8e-7).

## Run time

These times come from the training logs: median epoch time × number of epochs, so one 6-hour pause while the machine
slept is excluded. Most runs shared the GPU with one or two others, which roughly doubled epoch times. For example,
CIFAR-pair softmax took about 10 s per epoch alone and about 20 s shared. Expect up to about half these times when running
one job at a time, as `run_all_ext.sh` does.

| `run_all_ext.sh` section | runs | epochs each | time |
|---|---|---|---|
| CIFAR-pair (N = 128): rank sweep | softmax, rank 8, none, ranks 16 / 32 / 64 | 60 | ~1.6–2 h (softmax 20–39 min, rank 8: 11, none: 7, rank 16: 17, rank 32: 19, rank 64: 23 min) |
| CIFAR-pair: seeds 1 and 2 | softmax, rank 8, none (×2) | 60 | ~1.3 h |
| CIFAR-pair: hardware recipe | transfer 5 + fine-tune 30 + QAT 30 | – | ~35 min (QAT runs in fp32, so its epochs are about 2–3× slower) |
| CIFAR-pair-64 (N = 64): rank sweep | softmax, rank 8, none, rank 32 | 60 | ~37 min |
| CIFAR-pair-64: hardware recipe | transfer 5 + fine-tune 30 + QAT 30 | – | ~16 min |
| CIFAR-pair-64: RTL check | compile the testbench, then 18 cases × 8 heads | – | 1 s + ~4 min (about 14 s per case) |
| sCIFAR-16 (N = 256): rank sweep | softmax (`--flex`), rank 8, none, ranks 16 / 32 / 64 | 40 | ~1.5 h |
| sCIFAR-16: hardware recipe | transfer 5 + fine-tune 20 + QAT 20 | – | ~30 min |
| MQAR, 64 pairs (N = 128): rank sweep | softmax, rank 8, none, ranks 16 / 32 / 64 | 30 | ~1.3 h |
| MQAR, 64 pairs: hardware recipe | transfer 5 + fine-tune 15 + QAT 15 | – | ~30 min |
| MQAR, 128 pairs (N = 256) | softmax (`--flex`), rank 8, none, rank 32 | 30 | ~1 h |
| **Total** | 36 trainings + 4 hardware recipes + RTL check | | **~9.5 h** |

Other one-off steps:
- Pathfinder generation (dropped task, first use only): 37 s with 10 processes.
- `summarize.py`: under 1 s.
- `cost_model.py`: under 1 s.

## Hardware and software stack

| | |
|---|---|
| CPU | AMD Ryzen 5 7600X (6 cores, 12 threads) |
| GPU | NVIDIA GeForce RTX 3080, 10 GB (driver 610.88) |
| Memory | 15 GB visible to WSL |
| OS | Windows 11 (build 26300), WSL2 with Ubuntu 24.04.4 LTS (kernel 6.6.87.2-microsoft-standard-WSL2) |
| Training (conda env `ml`) | Python 3.11.15, PyTorch 2.11.0 + CUDA 13.0 (cuDNN 9.19), NumPy 2.4.4 |
| Numerics | bf16 autocast for float training. Float32 with TF32 off for QAT, bit-exact evaluation and the RTL check (as in `../transformer/train_vit.py`) |
| RTL simulation (conda env `hdl`) | Icarus Verilog 13.0 (`iverilog -g2005`, `vvp`) |

Memory limits on this machine:
- Up to two training jobs fit on the 10 GB GPU at once.
- A third job, or one softmax run at N = 1024, overflows GPU memory under WSL. The job either slows to 100+ s per epoch or
  fails with a CUDA launch failure.

## Files and how to run
Use conda env `ml`; the RTL check also needs `vvp` from env `hdl`. CIFAR-10 goes in `../data/cifar-10-batches-py`.

| file | role |
|---|---|
| `tasks.py` | task generators and loaders (Pathfinder images are cached in `../data/ext/`) |
| `models.py` | `TaskModel`: `vit.Block` for rank 8 (all modes, including `linear_q` and `hw_exact`); `FlexBlock` for rank r |
| `run.py` | `scratch` (one model from scratch) and `hw` (transfer, fine-tune, QAT, bit-exact eval); skips finished runs (`--force` retrains) |
| `rtl_check.py` | runs the heads of the `cifarpair64` 4-bit model through the RTL testbench (compile `compiled` in `../../hardware/sim` first) |
| `cost_model.py` | cycle model for a rank-r head, built on `dataflow_model.lin_head` / `smx_head` |
| `summarize.py` | writes `../result/vit_ext/summary.md` |
| `run_all_ext.sh` | runs everything in order (about 10 h on an RTX 3080); finished runs are skipped |

Kept checkpoints: `cifarpair64/softmax_r8_s0.pth` (the teacher) and `cifarpair64/hw_linear_q_s0.pth` (the 4-bit model
`rtl_check.py` uses). The other checkpoints are left out of git because of their size; `run_all_ext.sh` retrains them.

```bash
bash run_all_ext.sh                              # everything (skips finished runs)
python rtl_check.py --task cifarpair64           # RTL check only (uses the kept 4-bit checkpoint)
python run.py scratch --task cifarpair --mixer linear_flex --rank 32 --epochs 60 --force
```
