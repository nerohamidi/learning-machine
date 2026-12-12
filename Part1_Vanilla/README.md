# Part 1: Vanilla

## software/ (Step 1, and the stimulus for Step 4)

| Path | What |
|---|---|
| `net/vgg_quant_squeeze.py` | VGG16_quant with `features[27]` squeezed to 8→8 channels, BatchNorm removed after it |
| `models/quant_layer.py` | Course quantizer (copied unchanged from the course repo) |
| `scripts/train_squeeze.py` | 4-bit QAT (starts from the HW6 4-bit VGG16 checkpoint, outside this repo) |
| `scripts/verify_squeeze.py` | Accuracy and `psum_recovered` vs. the pre-hooked input of `features[29]` |
| `scripts/gen_stimulus.py` | Writes `activation.txt`, `weight_kij0-8.txt`, `psum.txt` (and `psum_kij`, `acc_address`, `out`) into `../hardware/sim` |
| `scripts/gen_tiled_stimulus.py` | Stimulus for tiled layers; shared with Part 3 alpha 1 |
| `scripts/gen_part2_stimulus.py` | Part 2 stimulus and expected outputs from `part2_input_frames/` (Part 2 reuses this model) → `Part2_Diff_Processing/sim` |
| `part2_input_frames/` | Provided Part 2 frames X0–X3 (the updated, unsigned 8-bit batch of 2026-11-23) |
| `result/` | Training log and stdout of training/verification (checkpoint: see the top-level README) |

Results: 91.60% on CIFAR-10; `psum_recovered` matches the next layer's input exactly.
`result/verify_stdout.txt` shows 91.65% for the same checkpoint. The checkpoint was saved after the 53rd epoch, which the
training log numbers as epoch 52. Training evaluated it with TF32 convolutions (the PyTorch/cuDNN default on Ampere GPUs);
`verify_squeeze.py` turns TF32 off for the bit-exact `psum_recovered` check, which moves the score by 5 of the 10,000 test images.
We report the training-time 91.60%.

```bash
cd Part1_Vanilla/software
python scripts/verify_squeeze.py
python scripts/gen_stimulus.py          # -> ../hardware/sim
```

## hardware/ (Steps 2–4)

`verilog/` is the Part 1 RTL (core, corelet, MAC array, L0, OFIFO, SFU, SRAM models) and `core_tb.v`, which acts as the
controller and runs all seven stages. The Part 2 and alpha RTL extends this design; it is kept separate in those folders.

```bash
cd Part1_Vanilla/hardware/sim
iverilog -c filelist && vvp a.out
```

Expected: 0 mismatches for raw psums (324), accumulation (16), ReLU (16) and stored outputs (16), then
`No error detected`. `sim.log` is a saved run; `core_tb.gtkw` is a GTKWave layout for `core_tb.vcd`.

FPGA mapping (Step 5) is in `Part4_docs/fpga`.
