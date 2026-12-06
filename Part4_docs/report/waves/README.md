# Waveforms behind the report's GTKWave figures

`vcd/` holds the simulation dumps (git-ignored by the repo's `*.vcd` rule, ~200 MB in total: **keep the local copies**,
they are what the figures are made from). `logs/` has each run's testbench output, `gtkw/<name>/` the exact GTKWave view
of each figure (open it with `cd gtkw/<name> && gtkwave fig.gtkw`). Figures: `../scripts/make_v3_gtkwave_figs.py`.

Before re-running anything, check here: every run below passed and matches the current RTL (sources compared on
2026-12-05). Time axis in all dumps: 1 clock = 1000 ps, so GTKWave's "ns" = clock cycles.

| file | what | made with (run in a copy of the folder; `iverilog`/`vvp` from conda env `hdl`) | result (log) |
|---|---|---|---|
| `part1_template.vcd` | Part 1, course template testbench, `features[27]` | `Part1_Vanilla/hardware/sim`: `iverilog -c filelist && vvp a.out` (2026-12-05 09:18 regression run; sources identical to the repo) | No error detected, 16/16 vectors (`part1_template.log`) |
| `part1_f27_fast0.vcd` | WS tiled testbench, template schedule, f27 | `Part3_Alphas/alpha1/hardware/sim`: `iverilog -o compiled_tiled -c filelist_tiled && vvp compiled_tiled +dir=stim_f27 +fast=0 +vcd` | PASS, 2,213 cycles |
| `part1_f27_fast1.vcd` | same, optimized schedule | same, `+fast=1` | PASS, 1,115 cycles (1.99x) |
| `part2_diff.vcd` | Part 2, differential mode, corrected Nov 23 frames (top-level signals only) | `Part2_Diff_Processing/sim`: `iverilog -c filelist && vvp a.out +vcd` (~2 min) | PASS, 45 passes, 17,842 cycles, frames exact |
| `alpha3_attn_l0.vcd` | Alpha 3, ViT layer 0, 8 attention heads | `Part3_Alphas/alpha3/hardware/sim`: `iverilog -c filelist && vvp a.out +vcd` | PASS, 364 cycles per head |
| `alpha2_f27_addr0.vcd` | Alpha 2, RTL address generator (W = 8), f27 image 0, no skipping | `Part3_Alphas/alpha2/hardware/sim_zg_addr`: `iverilog -g2005 -o compiled_win_rtl_w8 -c filelist_win_rtl && vvp -n compiled_win_rtl_w8 +dir=../sim/stim_f27 +fast=1 +zg=1 +addr=0 +vcd` | PASS, 1,115 cycles |
| `alpha2_f27_addr2.vcd` | same, zero skip | same, `+addr=2` | PASS, 849 cycles (-23.9%) |

Older dumps elsewhere are stale: `Part1_Vanilla/hardware/sim/core_tb.vcd` (Nov 30, before the Dec 4 Part 1 change) and
`final_project_prep/project/hardware/sim/core_tb_p2.vcd` (Nov 21, before the corrected frames).
