# FPGA report (Part 1, Step 5)

`corelet.v` mapped onto the Cyclone IV GX EP4CGX150DF31I7AD. The required parts (Part 1 and Part 2) are mapped with
**Quartus Prime Lite 19.1** (19.1.0 Build 670), the version the spec names. The final design (Part 2 + all alphas) used
Quartus Prime Lite 20.1 (20.1.0 Build 711). Frequency is the slow corner (1200 mV, 100 °C); power uses a 20% toggle rate
and is reported at Fmax. The earlier 20.1 runs of Parts 1 and 2 are kept in `archive_quartus20.1/` (its README compares
them with the 19.1 runs).

| Design | Quartus | Reports | Fmax (slow 100 °C) | Total power | Logic elements | Registers | 9-bit multipliers |
|---|---|---|---|---|---|---|---|
| Part 1 | 19.1 | `reports/` | 75.55 MHz | 474.54 mW | 17,280 | 11,937 | 0 |
| Part 2 | 19.1 | `reports_p2/` | 68.64 MHz | 581.83 mW | 29,872 | 12,624 | 0 |
| Final (Part 2 + all alphas) | 20.1 | `reports_alpha/` | 50.32 MHz | 429.78 mW | 27,782 | 15,678 | 64 |

Power breakdown at Fmax (core dynamic / core static / I/O): Part 1 176.74 / 119.96 / 177.84 mW; Part 2 263.78 /
120.45 / 197.59 mW; final 199.15 / 120.31 / 110.32 mW. `reports_alpha/run1_*` and `run2_*` are earlier final-design runs
with the attention divider unpipelined and pipelined.

## Core-only Fmax (virtual pins)

With the corelet as the top level, its ports become FPGA pins, and pin paths set the Fmax above. In the real system
the corelet's ports connect to SRAMs on the same chip, so we also fit each design with every port except `clk` as a
virtual pin and report the register-to-register Fmax (same device, settings and slow corner). The final report gives
both sets of numbers. `reports_vpin_noos/` is the final design with the output-stationary controls tied off (`corelet_noos.v`),
which isolates what the WS/OS switch costs: +6,198 LEs (29%), +2,473 registers (19%), and 83.60 → 80.54 MHz.

| Design | Quartus | Reports | Reg-to-reg Fmax (slow 100 °C) | Logic elements | Registers | 9-bit multipliers |
|---|---|---|---|---|---|---|
| Part 1 | 19.1 | `reports_vpin_p1/` | 119.67 MHz | 17,414 | 11,937 | 0 |
| Part 2 | 19.1 | `reports_vpin_p2/` | 104.19 MHz | 29,698 | 12,624 | 0 |
| Final, OS tied off | 20.1 | `reports_vpin_noos/` | 83.60 MHz | 21,531 | 13,205 | 64 |
| Final | 20.1 | `reports_vpin/` | 80.54 MHz | 27,729 | 15,678 | 64 |

The zero-skip address generator (alpha 2 extension) was fitted the same way beside the final corelet with Quartus 20.1:
80.14 MHz, 30,232 LEs, 16,374 registers, 6,912 memory bits (reports in `Part3_Alphas/alpha2/hardware/sim_zg_addr/fpga/reports/`).

Each `reports_vpin_*` folder keeps the copy of `run_flow_vpin.tcl` it was run with (the port lists differ per design).

## Files

| File | What |
|---|---|
| `run_flow.tcl` | Full flow: synthesis, fit, assembler, timing, power (20% toggle) |
| `corelet.qpf`, `corelet.qsf`, `corelet.sdc` | Quartus project (created by 19.1 for Part 1), 250 MHz constraint used to find Fmax |
| `corelet_fmax.sdc`, `power_at_fmax.tcl` | Re-run power with the clock set to the measured Fmax (`reports_p2/` has its own `corelet_fmax.sdc`) |
| `report_regreg.tcl`, `worst_io.tcl` | Register-to-register and worst I/O path reports |
| `run_flow_vpin.tcl`, `sta_regreg.tcl`, `corelet_regreg.sdc` | Virtual-pin fit and its register-to-register timing (`regreg_vpin.txt`) |
| `rtl_part2/` | The Part 2 corelet RTL the Part 2 runs used (before the alphas were added) |
| `archive_quartus20.1/` | The earlier Quartus 20.1 runs of Parts 1 and 2 (normal and virtual-pin), the 20.1 project files and Fmax SDC |

```bash
cd Part4_docs/fpga
quartus_sh -t run_flow.tcl                                                 # Part 1 RTL (Quartus 19.1) -> reports/
RTL=rtl_part2 quartus_sh -t run_flow.tcl                                   # Part 2 RTL (Quartus 19.1) -> reports_p2/
RTL=../../Part3_Alphas/alpha1/hardware/verilog quartus_sh -t run_flow.tcl  # final RTL (Quartus 20.1) -> reports_alpha/
quartus_sh -t run_flow_vpin.tcl && quartus_sta -t sta_regreg.tcl          # final RTL, virtual pins -> regreg_vpin.txt
```

Power at Fmax: `quartus_sh -t power_at_fmax.tcl <period>` (Part 1: 13.24 ns, Part 2: 14.57 ns). `run_flow_vpin.tcl` reads
its RTL from `../verilog` (a build folder beside a copy of the design's `verilog/`). `reports/` belongs to
`Part1_Vanilla/hardware/verilog`, `reports_p2/` to `rtl_part2/`, and `reports_alpha/` to the final RTL found in
`Part2_Diff_Processing/verilog` and each `Part3_Alphas/*/hardware/verilog`.
