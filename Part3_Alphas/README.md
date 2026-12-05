# Part 3: +alpha

| Folder | +alpha | Main result |
|---|---|---|
| `alpha1/` | Switching between weight- and output-stationary dataflow at run time. Also tiled multi-layer WS verification and the matrix-product cycle sweep | 5.2–7.3× fewer cycles on the squeezed layers; VGG16 energy–delay 0.55× (model); OS core energy 2.9–3.7× lower (measured) |
| `alpha2/` | Zero-guard gating in the PEs and guarded SRAM fetch of all-zero words. Also the full regression and the gate-level netlist simulation with measured power | Same outputs; array energy −12 to −46% (model); core energy −0.4 to −2.0% (measured) |
| `alpha3/` | 4-bit linear-attention ViT; attention core mapped on the array and SFU. Also tasks on which attention matters (added after the poster session) | 82.09% on CIFAR-10, 144/144 heads bit-exact, 364 cycles per head, ≥ 4.7× fewer than softmax (measured) |

The numbering matches the progress report and the report's section titles.

All alphas live in one final RTL design (74-bit instruction word). Each `hardware/verilog/` folder holds a full copy of it,
so each folder works on its own; they differ in the testbenches and stimulus.
The final FPGA numbers (50.32 MHz, 429.78 mW) are in `Part4_docs/fpga/reports_alpha`.
