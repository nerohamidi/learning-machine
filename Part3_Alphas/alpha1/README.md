# Alpha 1: Switching between weight- and output-stationary dataflow

The PE switches between weight-stationary (WS) and output-stationary (OS) dataflow at run time (IFIFO + weight SRAM,
74-bit instruction). OS takes 5.2–7.3× fewer cycles on the squeezed layers. The WS baseline is the tiled testbench, which
also verifies the tiled layers `features[24]`, `[27]` and `[29]` (template and optimized schedule). A cycle model, exact
against the RTL, plus Eyeriss memory costs picks the dataflow per VGG16 layer: energy–delay 0.55× of WS-only (model).

The RTL is the final design with every alpha; zero-guard gating (alpha 2) is off by default here (`+zg=1` turns it on).
The measured core energy of WS vs OS (gate-level, 3.7× / 2.9× less for OS on `features[27]` / `[24]`) is in
`Part3_Alphas/alpha2/hardware/sim_gl/`.

## hardware/

| File | What |
|---|---|
| `verilog/core_tb.v` | OS testbench (`features[27]`, stimulus at the `sim/` root; `+dir=stim_os_f24` etc. for other cases) |
| `verilog/core_tb_tiled.v` | WS tiled testbench (`+dir=stim_f24/27/29`, `+fast=1` optimized, `+fast=0` template) |
| `sim/filelist`, `filelist_tiled` | `filelist` builds `core_tb.v`; `filelist_tiled` builds the WS testbench |
| `sim/stim_os_*/`, `stim_f*/` | OS and WS stimulus for `features[24]/[27]/[29]`, plus a dense random OS case |
| `sim/os_runs.log`, `tiled_runs.log`, `regression.log` | Saved runs (`regression.log`: WS, 50 images on `[27]`, 5 each on `[24]`/`[29]`, all pass) |
| `sim/regress_os_images.sh` | OS over many images: 50 on `[27]`, 5 each on `[24]`/`[29]`, gating off and on → `os_img_logs/summary.txt` (120/120 PASS) |
| `sim/run_gemm.sh`, `summarize_gemm.py` | 12 matrix products (ViT block and softmax QKᵀ/PV at N = 64, 256), 39 RTL runs → `gemm_logs/summary.md`: cycle model exact on all; softmax's two products alone ≥ 4.7× the linear head |

```bash
cd Part3_Alphas/alpha1/hardware/sim
iverilog -c filelist && vvp a.out                 # OS on features[27]
vvp a.out +dir=stim_os_f24                        # other OS cases
iverilog -o compiled_tiled -c filelist_tiled && vvp compiled_tiled +dir=stim_f24 +fast=1   # WS baseline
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

The stimulus scripts load the Part 1 model code and checkpoint from `Part1_Vanilla/software`.
