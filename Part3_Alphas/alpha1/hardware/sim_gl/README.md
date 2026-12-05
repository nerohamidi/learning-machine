# Gate-level simulation of the FPGA corelet, and power measured from the simulation

The final corelet (`../verilog`, all alphas) is fitted in Quartus. Its post-fit netlist is simulated in iverilog with the
same testbenches and stimulus as `../sim`, at 50 MHz (the final Fmax is 50.32 MHz). This does two things:

1. **Checks the netlist.** Every run compares its outputs with the expected files: 16/16 runs pass (`logs/*.log`).
2. **Measures power from real activity.** The VCD of each run, cut to the window the testbench measures, goes into the
   Quartus power analyzer in place of the 20% default toggle rate (confidence "High": 100% of signals come from the
   simulation). Results: `reports/summary.md` (table), `reports/energy.csv`, and `reports/<run>/` per run.

What it shows (`reports/summary.md`): OS uses 3.7× (`features[27]`) and 2.9× (`features[24]`) less core energy than WS;
Part 2 differential uses 75.4 µJ vs 111.8 µJ conventional (1.48×; re-measured 2026-12-05 on the updated course frames); zero gating saves 0.4–2.0% of core energy (2–9% of
the array). The clock enable does not stop the clock tree, which is 36–47% of the energy.

| File | What |
|---|---|
| `make_gl_tbs.sh` | Copies the RTL testbenches with a 50 MHz clock and a corelet-only VCD dump (`gl_dump.vh`) |
| `core_gl.v`, `filelist_gl_*` | `core` with the netlist wrapper in place of `corelet`; one filelist per testbench |
| `compile_gl.sh` | Builds the five gate-level simulators (~3 min each) |
| `run_gl_power.sh` | Simulates, cuts the VCD (`vcd_window.py`) and runs `quartus_pow` per workload |
| `pow_extract.py`, `summarize_gl.py` | Per-block power from the Quartus report; summary table |
| `logs/`, `reports/` | Saved runs and power reports |

## Rerun

The netlist is not in git (45 MB, plus Intel's simulation libraries). Make it from a fitted final-design project
(`Part4_docs/fpga`, `RTL=../../Part3_Alphas/alpha1/hardware/verilog quartus_sh -t run_flow.tcl`):

```bash
quartus_eda corelet -c corelet --simulation --tool=modelsim --format=verilog --flatten_buses=on --output_directory=sim_gl_flat
# copy sim_gl_flat/corelet.vo to netlist/, and cycloneiv_atoms.v and altera_primitives.v from quartus/eda/sim_lib
python3 extract_cells.py netlist/cycloneiv_atoms.v netlist/corelet.vo > netlist/cycloneiv_cells.v
python3 make_wrapper.py netlist/corelet.vo
./compile_gl.sh
./run_gl_power.sh -j 4 p1 ws_f27_zg0 ws_f27_zg1 os_f27_zg0 os_f27_zg1 attn_l0_zg0 p2_diff_zg0 p2_conv   # names: see args_of
python3 summarize_gl.py > reports/summary.md
```

`run_gl_power.sh` calls Quartus on Windows from WSL; set `WIN` / `WINDOS` to your copy of the fitted project.
The simulations run from `../sim`, so they use its stimulus folders.
