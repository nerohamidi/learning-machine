# Part 3: +alpha

| Folder | +alpha | Main result |
|---|---|---|
| `alpha1/` | Array efficiency: (a) the array switches between weight- and output-stationary at run time; (b) zero-guard gating in the PEs and guarded SRAM fetch of all-zero words. Also tiled multi-layer WS verification | (a) 5.2–7.3× fewer cycles on the squeezed layers, VGG16 energy–delay 0.55× (model); (b) same outputs, array energy −12 to −46% (model) |
| `alpha2/` | 4-bit linear-attention ViT; attention core mapped on the array and SFU | 82.09% on CIFAR-10, 144/144 heads bit-exact, 8.9× fewer cycles per head than softmax |

The progress report lists three alphas: its Alpha 1 (WS/OS) and Alpha 2 (gating) are both in `alpha1/`, and its Alpha 3
(linear attention) is `alpha2/`.

All alphas live in one final RTL design (74-bit instruction word). Each `hardware/verilog/` folder holds a full copy of it,
so each folder works on its own; they differ in the testbenches and stimulus.
The final FPGA numbers (50.32 MHz, 429.78 mW) are in `Part4_docs/fpga/reports_alpha`.
