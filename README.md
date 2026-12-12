# ECE284 Final Project: VGG16 on an 8×8 Systolic Array

Team Learning Machine: Nero Hamidi, Max Shi, Justin Song, Tong Linghu.

Spec: [`Part4_docs/instructions.md`](Part4_docs/instructions.md). The repository follows the course submission structure exactly.

## Layout

```
Part1_Vanilla/
├── software/            VGG16 QAT (features[27] squeezed to 8→8), psum check, stimulus generation
└── hardware/
    ├── verilog/         Part 1 RTL + core_tb.v
    └── sim/             filelist, activation.txt, weight_kij0-8.txt, psum.txt (+ psum_kij, acc_address, out)
Part2_Diff_Processing/   Differential video-frame processing
├── verilog/             RTL + core_tb.v
└── sim/                 filelist, stimulus (X0 nibbles, ΔX1–3, weights) and expected outputs y0–y3.txt
Part3_Alphas/
├── alpha1/              Alpha 1: WS/OS dataflow switching (+ tiled WS verification, matrix-product cycle sweep)
├── alpha2/              Alpha 2: zero-guard gating (+ the full regression, gate-level netlist simulation with measured power,
│                        and zero skipping by addressing with its address generator in RTL)
└── alpha3/              Alpha 3: 4-bit linear-attention ViT and its attention core in RTL (+ tasks that need attention)
Part4_docs/              Report (+ archived earlier version), poster, progress report, presentation plans, FPGA report, spec
```

Every hardware folder works on its own: its `verilog/` holds every design file it needs, and its `sim/` holds
`filelist` (paths relative to `sim/`) and the stimulus files, opened by name.

| Folder | Project step |
|---|---|
| `Part1_Vanilla/software` | Part 1, Step 1: QAT, 91.60% on CIFAR-10 |
| `Part1_Vanilla/hardware` | Part 1, Steps 2–4: RTL core, testbench, verification (0 mismatches) |
| `Part4_docs/fpga` | Part 1, Step 5: FPGA mapping with Quartus 19.1 (75.55 MHz, 474.54 mW; 119.67 MHz register-to-register with virtual pins) |
| `Part3_Alphas` | Part 1, Step 6: +alpha. Alpha 1 = WS/OS switching, alpha 2 = zero-guard gating, alpha 3 = linear attention (same numbering as the report and progress report) |
| `Part2_Diff_Processing` | Part 2: 45 vs 72 passes, 17,842 vs 28,081 cycles (1.57×) |
| `Part4_docs` | Part 3: report (`report/report_v3.1.pdf`; earlier versions in `report/archived_reports/`) and poster |

## Trained model (download first)

The Part 1 checkpoint (71 MB) is not in git. Download it from Google Drive:

**https://drive.google.com/file/d/1J1xARZzBRBFzddxVDRegyoGBF_UJmCwP/view?usp=sharing**

and put it at `Part1_Vanilla/software/result/vgg16_quant_4bit_squeeze8/model_best.pth.tar`:

```bash
pip install gdown
gdown 1J1xARZzBRBFzddxVDRegyoGBF_UJmCwP -O Part1_Vanilla/software/result/vgg16_quant_4bit_squeeze8/model_best.pth.tar
```

The Part 2 stimulus script (`Part1_Vanilla/software/scripts/gen_part2_stimulus.py`) and the alpha 1 scripts load the same
checkpoint and model code from `Part1_Vanilla/software`.
CIFAR-10 is not in the repo; the scripts download it into `software/data/` on first run.

## How to run the hardware

From inside any `sim/` folder (Icarus Verilog shown; `iveri filelist` / `irun` work the same way):

```bash
cd Part1_Vanilla/hardware/sim            && iverilog -c filelist && vvp a.out   # "No error detected"
cd Part2_Diff_Processing/sim             && iverilog -c filelist && vvp a.out   # differential mode, ~100 s; +mode=conv for the 8-bit baseline
cd Part3_Alphas/alpha1/hardware/sim      && iverilog -c filelist && vvp a.out   # output-stationary features[27]
cd Part3_Alphas/alpha2/hardware/sim      && iverilog -c filelist && vvp a.out   # the same with zero-guard gating on (+zg=0 off)
cd Part3_Alphas/alpha2/hardware/sim_zg_addr && ./run_zg_addr.sh                  # zero skipping by addressing, RTL address generator (~40 min)
cd Part3_Alphas/alpha3/hardware/sim      && iverilog -c filelist && vvp a.out   # attention core, ViT layer 0, 8 heads
```

Each folder's README lists the extra testbenches, stimulus sets and scripts.

## Hardware and software stack

All results in this repository were produced on one machine:

| | |
|---|---|
| CPU | AMD Ryzen 5 7600X (6 cores, 12 threads) |
| GPU | NVIDIA GeForce RTX 3080, 10 GB (driver 610.88) |
| Memory | 15 GB visible to WSL |
| OS | Windows 11 (build 26300), WSL2 with Ubuntu 24.04.4 LTS (kernel 6.6.87.2-microsoft-standard-WSL2) |
| Training and stimulus scripts (conda env `ml`) | Python 3.11.15, PyTorch 2.11.0 + CUDA 13.0 (cuDNN 9.19), NumPy 2.4.4 |
| RTL and gate-level simulation (conda env `hdl`) | Icarus Verilog 13.0 (`iverilog`, `vvp`), GTKWave 3.3.121 for waveforms |
| FPGA synthesis, timing and power | Intel Quartus Prime Lite 19.1.0 (Build 670), the version the spec names, for the required parts (Parts 1 and 2, including their virtual-pin fits); Quartus Prime Lite 20.1.0 (Build 711) for the final (+alpha) design and the post-fit netlist export for the gate-level runs. Both run on Windows. |
| Report and poster | TeX Live 2023 (pdfTeX 1.40.25), latexmk 4.83 |

Bit-exact checks (psum recovery, hardware-exact ViT, stimulus generation) run in float32 with TF32 off; float training uses
bf16 autocast. Up to two training jobs fit on the 10 GB GPU at once; a third overflows GPU memory under WSL.
Run times for the attention-task study are in `Part3_Alphas/alpha3/software/transformer_ext/README.md`.
