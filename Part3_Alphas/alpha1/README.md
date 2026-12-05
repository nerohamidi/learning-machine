# Alpha 1: Array efficiency (WS/OS switching + zero-guard gating)

**(a) WS/OS switching.** The PE switches between weight-stationary (WS) and output-stationary (OS) dataflow at run time
(IFIFO + weight SRAM, 74-bit instruction). OS takes 5.2–7.3× fewer cycles on the squeezed layers. The WS baseline is the
tiled testbench, which also verifies the tiled layers `features[24]`, `[27]` and `[29]` (template and optimized schedule).

**(b) Zero-guard gating.** With `+zg=1`, a PE whose operand is zero holds its registers instead of switching, and all-zero
activation/weight words are neither written to nor read from SRAM (a guard bit per word stands in for them). Outputs
stay identical. `verilog/toggle_mon.vh` counts register toggles and SRAM accesses for the energy model.

Gating applies to every workload, so this folder holds the full regression: every testbench and stimulus set, each with
gating off and on.

## hardware/

| File | What |
|---|---|
| `verilog/core_tb.v` | OS testbench, gating on by default (`features[27]`, stimulus at the `sim/` root; `+zg=0` turns gating off, `+dir=stim_os_f24` etc. for other cases) |
| `verilog/core_tb_tiled.v` | WS tiled testbench (`+dir=stim_f24/27/29`, `+fast=1` optimized, `+fast=0` template, `+zg=0/1`) |
| `verilog/core_tb_part1.v`, `core_tb_p2.v`, `core_tb_attn.v` | Part 1, Part 2 and attention testbenches, run on this RTL by the regression |
| `sim/filelist`, `filelist_*` | `filelist` builds `core_tb.v`; one `filelist_*` per other testbench |
| `sim/stim*/` | Stimulus for every case |
| `sim/run_alpha.sh`, `summarize_alpha.py` | Full regression (25 runs) → `alpha_logs/`, tables → `alpha_logs/summary.md` (26/26 PASS incl. attention regression) |
| `sim/os_runs.log`, `tiled_runs.log`, `regression.log` | Saved runs (`regression.log`: WS, 50 images on `[27]`, 5 each on `[24]`/`[29]`, all pass) |
| `sim/regress_os_images.sh` | OS over many images: 50 on `[27]`, 5 each on `[24]`/`[29]`, gating off and on → `os_img_logs/summary.txt` (120/120 PASS) |
| `sim/run_gemm.sh`, `summarize_gemm.py` | 12 matrix products (ViT block and softmax QKᵀ/PV at N = 64, 256), 39 RTL runs → `gemm_logs/summary.md`: cycle model exact on all; softmax's two products alone ≥ 4.7× the linear head |
| `sim_gl/` | Post-fit FPGA netlist simulated with these testbenches (16/16 PASS), and power measured from that activity → `sim_gl/reports/summary.md`; see `sim_gl/README.md` |

```bash
cd Part3_Alphas/alpha1/hardware/sim
iverilog -c filelist && vvp a.out                 # OS, gating on: MACs zero-guarded, SRAM accesses
vvp a.out +zg=0                                   # gating off
vvp a.out +dir=stim_os_f24                        # other OS cases
iverilog -o compiled_tiled -c filelist_tiled && vvp compiled_tiled +dir=stim_f24 +fast=1   # WS baseline
./run_alpha.sh && python3 summarize_alpha.py > alpha_logs/summary.md                      # everything (~5 min)
bash regress_os_images.sh                                                                  # OS, 60 images x zg 0/1
./run_gemm.sh && python3 summarize_gemm.py > gemm_logs/summary.md                          # matrix-product sweep
```

## software/

| File | What |
|---|---|
| `scripts/gen_os_stimulus.py` | OS stimulus (`--out ../hardware/sim` for the default case, `../hardware/sim/stim_os_f24`, …) |
| `scripts/regression.py` | Multi-image WS regression over `features[24]/[27]/[29]` (generates stimulus, runs `compiled_tiled`) |
| `scripts/gen_gemm_stimulus.py` | Random matrix-product stimulus in the OS / WS file formats (used by `run_gemm.sh`) |
| `scripts/dataflow_model.py` | Cycle model (exact against the RTL) + Eyeriss memory costs → per-layer WS/OS choice and EDP → `result/dataflow_model.md` |
| `scripts/zg_energy_model.py` | Toggle/SRAM counts in `hardware/sim/alpha_logs/` → gating energy (`alpha_logs/zg_energy_model.md`): array −12 to −14% (WS), −36 to −46% (OS); on-chip −0.4 to −2.4% |

The stimulus scripts load the Part 1 model code and checkpoint from `Part1_Vanilla/software`.
