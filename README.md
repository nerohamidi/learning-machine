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
├── alpha1/              Array efficiency: WS/OS switching + zero-guard gating (also holds the full regression)
└── alpha2/              4-bit linear-attention ViT and its attention core in RTL (+ tasks that need attention)
Part4_docs/              Report (+ archived earlier version), poster, progress report, presentation plans, FPGA report, spec
```

Every hardware folder works on its own: its `verilog/` holds every design file it needs, and its `sim/` holds
`filelist` (paths relative to `sim/`) and the stimulus files, opened by name.

| Folder | Project step |
|---|---|
| `Part1_Vanilla/software` | Part 1, Step 1: QAT, 91.60% on CIFAR-10 |
| `Part1_Vanilla/hardware` | Part 1, Steps 2–4: RTL core, testbench, verification (0 mismatches) |
| `Part4_docs/fpga` | Part 1, Step 5: FPGA mapping (75.34 MHz, 462.96 mW; 123.32 MHz register-to-register with virtual pins) |
| `Part3_Alphas` | Part 1, Step 6: +alpha (alpha 1 also holds the full regression, the gate-level netlist simulation with measured power, and the matrix-product cycle sweep) |
| `Part2_Diff_Processing` | Part 2: 45 vs 72 passes, 17,842 vs 28,081 cycles (1.57×) |
| `Part4_docs` | Part 3: report (`report/report.pdf`; earlier version in `report/archive_neurips_report/`) and poster |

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
cd Part3_Alphas/alpha1/hardware/sim      && iverilog -c filelist && vvp a.out   # output-stationary features[27], zero gating on (+zg=0 off)
cd Part3_Alphas/alpha2/hardware/sim      && iverilog -c filelist && vvp a.out   # attention core, ViT layer 0, 8 heads
```

Each folder's README lists the extra testbenches, stimulus sets and scripts.
