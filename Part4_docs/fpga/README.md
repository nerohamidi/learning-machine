# FPGA report (Part 1, Step 5)

`corelet.v` mapped onto the Cyclone IV GX EP4CGX150DF31I7AD. The spec names Quartus Prime 19.1; these runs used
Quartus Prime Lite 20.1. Frequency is the slow corner (1200 mV, 100 °C); power uses a 20% toggle rate and is
reported at Fmax.

| Design | Reports | Fmax (slow 100 °C) | Total power | Logic elements | Registers | 9-bit multipliers |
|---|---|---|---|---|---|---|
| Part 1 | `reports/` | 75.34 MHz | 462.96 mW | 17,326 | 11,937 | 0 |
| Part 2 | `reports_p2/` | 68.34 MHz | 588.95 mW | 29,686 | 12,624 | 0 |
| Final (Part 2 + all alphas) | `reports_alpha/` | 50.32 MHz | 429.78 mW | 27,782 | 15,678 | 64 |

Power breakdown at Fmax (core dynamic / core static / I/O): Part 1 164.50 / 119.92 / 178.54 mW; Part 2 271.60 /
120.51 / 196.84 mW; final 199.15 / 120.31 / 110.32 mW. `reports_alpha/run1_*` and `run2_*` are earlier final-design runs
with the attention divider unpipelined and pipelined.

## Core-only Fmax (virtual pins)

With the corelet as the top level, its ports become FPGA pins, and pin paths set the Fmax above. In the real system
the corelet's ports connect to SRAMs on the same chip, so we also fit each design with every port except `clk` as a
virtual pin and report the register-to-register Fmax (same device, settings and slow corner). The final report gives
both sets of numbers. `reports_vpin_noos/` is the final design with the output-stationary controls tied off (`corelet_noos.v`),
which isolates what the WS/OS switch costs: +6,198 LEs (29%), +2,473 registers (19%), and 83.60 → 80.54 MHz.

| Design | Reports | Reg-to-reg Fmax (slow 100 °C) | Logic elements | Registers | 9-bit multipliers |
|---|---|---|---|---|---|
| Part 1 | `reports_vpin_p1/` | 123.32 MHz | 17,419 | 11,937 | 0 |
| Part 2 | `reports_vpin_p2/` | 111.68 MHz | 29,570 | 12,624 | 0 |
| Final, OS tied off | `reports_vpin_noos/` | 83.60 MHz | 21,531 | 13,205 | 64 |
| Final | `reports_vpin/` | 80.54 MHz | 27,729 | 15,678 | 64 |

The zero-skip address generator (alpha 2 extension) was fitted the same way beside the final corelet: 80.14 MHz, 30,232 LEs,
16,374 registers, 6,912 memory bits (reports in `Part3_Alphas/alpha2/hardware/sim_zg_addr/fpga/reports/`).

Each `reports_vpin_*` folder keeps the copy of `run_flow_vpin.tcl` it was run with (the port lists differ per design).

## Files

| File | What |
|---|---|
| `run_flow.tcl` | Full flow: synthesis, fit, assembler, timing, power (20% toggle) |
| `corelet.qpf`, `corelet.qsf`, `corelet.sdc` | Quartus project, 250 MHz constraint used to find Fmax |
| `corelet_fmax.sdc`, `power_at_fmax.tcl` | Re-run power with the clock set to the measured Fmax |
| `report_regreg.tcl`, `worst_io.tcl` | Register-to-register and worst I/O path reports |
| `run_flow_vpin.tcl`, `sta_regreg.tcl`, `corelet_regreg.sdc` | Virtual-pin fit and its register-to-register timing (`regreg_vpin.txt`) |

```bash
cd Part4_docs/fpga
quartus_sh -t run_flow.tcl                                               # Part 1 RTL
RTL=../../Part3_Alphas/alpha1/hardware/verilog quartus_sh -t run_flow.tcl  # final RTL
quartus_sh -t run_flow_vpin.tcl && quartus_sta -t sta_regreg.tcl          # final RTL, virtual pins -> regreg_vpin.txt
```

`reports/` belongs to `Part1_Vanilla/hardware/verilog`. `reports_alpha/` belongs to the final RTL found in
`Part2_Diff_Processing/verilog` and each `Part3_Alphas/*/hardware/verilog`. `reports_p2/` was measured on the Part 2 RTL
before the alphas were added; that version is not kept separately, so a run on today's Part 2 folder gives the final-design
numbers instead.
