# Part 2: Differential processing of video frames

| Path | What |
|---|---|
| `verilog/` | RTL (signed/unsigned PE mode, SFU shift-add and Y0 + W·ΔX reconstruction, dual-port psum SRAM) and `core_tb.v` |
| `sim/` | `filelist`, stimulus (`act_x0hi/lo`, `act_d1-3`, `weight_kij0-8`, `config.txt`), expected outputs `y0-y3.txt`, saved logs |

The inputs are the course's updated frames of 2026-11-23 (unsigned 8-bit; the first batch was signed), so both X0 nibbles
run with the PE in unsigned mode and the ΔX passes in signed mode (`config.txt` field 4 = 0; 1 would run the high nibble
signed). ΔX is computed by the testbench (emulating the host). `sim/analysis.txt` has the accuracy, saturation and
16-bit accumulator check (largest |Y| 12,514). `verilog/` is the final RTL, which also contains the alpha
features; they stay idle here. The Part 2 FPGA numbers in `Part4_docs/fpga/reports_p2` (Quartus 19.1) were measured on the RTL as it
stood when Part 2 was finished, before the alphas; that corelet RTL is kept in `Part4_docs/fpga/rtl_part2/`.

```bash
cd Part2_Diff_Processing/sim
iverilog -c filelist
vvp a.out               # differential: 45 passes, 17,842 cycles; y0-y3 exact
vvp a.out +mode=conv    # conventional 8-bit: 72 passes, 28,081 cycles
```

Each run takes about 100 s. The stimulus comes from `Part1_Vanilla/software/scripts/gen_part2_stimulus.py` (it uses the
Part 1 model and checkpoint; the provided frames are in `Part1_Vanilla/software/part2_input_frames/`):
`cd Part1_Vanilla/software && python scripts/gen_part2_stimulus.py --out ../../Part2_Diff_Processing/sim`.
