# Alpha 2: Zero-guard gating

With `+zg=1`, a PE whose operand is zero holds its registers instead of switching, and all-zero activation/weight words
are neither written to nor read from SRAM (a guard bit per word stands in for them). Outputs stay identical.
`verilog/toggle_mon.vh` counts register toggles and SRAM accesses.

Gating applies to every workload, so this folder holds the full regression: every testbench (Part 1, Part 2, WS, OS,
attention) and stimulus set, each with gating off and on. It also holds the gate-level simulation of the FPGA netlist,
which measures the core energy of every workload, with gating off and on.

Results: same outputs everywhere; modelled array energy −12 to −14% (WS) and −36 to −46% (OS), on-chip −0.4 to −2.4%;
measured on the post-fit netlist, core energy −0.4 to −2.0% (array −2 to −9%), because an FPGA clock enable does not stop
the clock tree (36–47% of the energy).

## hardware/

| File | What |
|---|---|
| `verilog/core_tb.v` | OS testbench, gating on by default (`features[27]`, stimulus at the `sim/` root; `+zg=0` turns gating off, `+dir=stim_os_f24` etc. for other cases) |
| `verilog/core_tb_tiled.v`, `core_tb_part1.v`, `core_tb_p2.v`, `core_tb_attn.v` | WS, Part 1, Part 2 and attention testbenches, run on this RTL by the regression |
| `sim/filelist`, `filelist_*` | `filelist` builds `core_tb.v`; one `filelist_*` per other testbench |
| `sim/stim*/` | Stimulus for every case |
| `sim/run_alpha.sh`, `summarize_alpha.py` | Full regression (25 runs) → `alpha_logs/`, tables → `alpha_logs/summary.md` (26/26 PASS incl. attention regression) |
| `sim_gl/` | Post-fit FPGA netlist simulated with these testbenches (16/16 PASS), and power measured from that activity → `sim_gl/reports/summary.md`; see `sim_gl/README.md` |

```bash
cd Part3_Alphas/alpha2/hardware/sim
iverilog -c filelist && vvp a.out                 # OS, gating on: MACs zero-guarded, SRAM accesses
vvp a.out +zg=0                                   # gating off
./run_alpha.sh && python3 summarize_alpha.py > alpha_logs/summary.md                      # everything (~5 min)
```

## software/

| File | What |
|---|---|
| `scripts/zg_energy_model.py` | Toggle/SRAM counts in `hardware/sim/alpha_logs/` → modelled gating energy (`alpha_logs/zg_energy_model.md`) |

The stimulus in `hardware/sim/` comes from the generators of the other parts (`Part1_Vanilla/software/scripts`,
`Part3_Alphas/alpha1/software/scripts/gen_os_stimulus.py`, `Part3_Alphas/alpha3/software/transformer/gen_attn_stimulus.py`).
