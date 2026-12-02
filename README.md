# ECE284 Final Project: VGG16 on an 8×8 Systolic Array

Team Learning Machine: Nero Hamidi, Max Shi, Justin Song, Tong Linghu.

Spec: [`instructions.md`](instructions.md).

## Trained model (download first)

The Part 1 checkpoint (4-bit VGG16, `features[27]` squeezed to 8→8, 91.60% on CIFAR-10) is 71 MB. It is not in git.
Download it from Google Drive:

**https://drive.google.com/file/d/1J1xARZzBRBFzddxVDRegyoGBF_UJmCwP/view?usp=sharing**

Put it at:

```
software/result/vgg16_quant_4bit_squeeze8/model_best.pth.tar
```

The Part 1 scripts (`verify_squeeze.py`, `gen_stimulus.py`, `gen_tiled_stimulus.py`, `regression.py`) load it from there.
`.gitignore` keeps it out of commits. To download from the command line:

```bash
pip install gdown
gdown 1J1xARZzBRBFzddxVDRegyoGBF_UJmCwP -O software/result/vgg16_quant_4bit_squeeze8/model_best.pth.tar
```

CIFAR-10 is not in the repo either; the scripts download it into `software/data/` on first run.

## Layout

| Path | What |
|---|---|
| `software/net/` | Quantized, squeezed VGG16 model |
| `software/scripts/` | QAT training, psum verification, stimulus generation (Part 1, tiled, OS, Part 2), regression, dataflow model |
| `software/transformer/` | +alpha: 4-bit linear-attention ViT and its bit-exact hardware attention reference |
| `software/result/` | Training/eval logs; ViT checkpoints in `vit/` |
| `part2/input_frames/` | Provided Part 2 frames X0–X3 |
| `hardware/verilog/` | Final RTL (Parts 1, 2 and +alpha); `verilog_part1/` is the Part 1-only snapshot |
| `hardware/sim/` | Testbenches (`core_tb*.v`), filelists, stimulus folders (`stim*`), regression script and logs |
| `hardware/fpga/` | Quartus project, flow/power scripts, and timing/power reports for each part |
| `report/` | Report source (`report.tex`), figures, figure scripts and `report.pdf` |
| `progress_report/` | Final progress report (`progress_report.tex`, `progress_report.pdf`): status of every step and the three +alphas |
| `poster/` | Poster (beamerposter, 36×27 in), `poster.pdf`; a strip of four plain-sentence findings across the top, and each talk section opens with a one-line "Big idea" box; uses the figures in `report/figs/` |
| `presentation/` | Presentation plan: speaking turns, script, Q&A prep and the lecture slides each turn draws on (references only; slide images are not in the repo). Goes with `poster/poster.pdf` |
| `alternative_presentation_plan/` | The team's timed speaking script (six turns) with review edits, Q&A prep including the post-fit-netlist measurements, and numbers to know |

## How to run

```bash
# software (Python + PyTorch), from software/
python scripts/verify_squeeze.py                     # needs the checkpoint above
python scripts/gen_stimulus.py                       # Part 1   -> ../hardware/sim/stim
python scripts/gen_part2_stimulus.py --out ../hardware/sim/stim_p2   # Part 2

# RTL (iverilog), from hardware/sim/. Every testbench compiles against the final RTL in hardware/verilog/.
# Part 1: template testbench (features[27]); prints "No error detected"
iverilog -g2005 -o compiled -c filelist && vvp compiled
# Part 1: tiled testbench on features[24]/[27]/[29] (+fast=1 = optimized controller, +fast=0 = template schedule)
iverilog -g2005 -o compiled_tiled -c filelist_tiled && vvp compiled_tiled +dir=stim_f24 +fast=1
# Part 2: differential vs conventional (~100 s each); prints passes, cycles and RESULT
iverilog -g2005 -o compiled_p2 -c filelist_p2
vvp compiled_p2 +mode=diff
vvp compiled_p2 +mode=conv
# +alpha: output-stationary mode and the attention core (+zg=1 turns on zero gating and the guarded SRAM fetch)
iverilog -g2005 -o compiled_os   -c filelist_os   && vvp compiled_os   +dir=stim_os_f24
iverilog -g2005 -o compiled_attn -c filelist_attn && vvp compiled_attn +dir=stim_attn_l0
# everything at once -> alpha_logs/, then the summary table
./run_alpha.sh && python3 summarize_alpha.py > alpha_logs/summary.md

# report, from report/
latexmk -pdf report.tex
# poster, from poster/ (needs the beamerposter, FiraSans and pgfplots TeX packages)
latexmk -pdf poster.tex
# presentation plan, from presentation/
latexmk -pdf presentation_plan.tex
# alternative (timed) presentation plan, from alternative_presentation_plan/
latexmk -pdf presentation_plan_simple.tex
```
