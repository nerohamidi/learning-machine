# Alpha 2: Linear attention

A 4-bit tiny ViT for CIFAR-10 whose softmax attention is replaced by linear attention: tokens are folded into a fixed
d×d state instead of an N×N score matrix. The attention core runs on the systolic array and SFU, bit-exact with the
PyTorch model. 82.09% on CIFAR-10 (hardware-exact), 144/144 heads match, 8.9× fewer cycles and 64× less buffer per head
than softmax at N = 64.

## hardware/

| File | What |
|---|---|
| `verilog/core_tb.v` | Attention testbench (default: ViT layer 0, image 0, all 8 heads; stimulus at the `sim/` root) |
| `sim/stim_attn_rand/` | Random-operand case (`+dir=stim_attn_rand`) |
| `sim/regress_alpha/` | Stimulus of the 18 (layer, image) regression cases |
| `sim/alpha_logs/attn_regression.log` | 18/18 cases pass (144 heads) |

The softmax comparison is measured in alpha 1 (`Part3_Alphas/alpha1/hardware/sim/gemm_logs/summary.md`): QKᵀ and PV
alone take 1,720 cycles per head at N = 64 (≥ 4.7× the 364-cycle linear head) and 19,168 at N = 256. The gate-level power
of the attention core is in `Part3_Alphas/alpha1/hardware/sim_gl/`.

```bash
cd Part3_Alphas/alpha2/hardware/sim
iverilog -c filelist && vvp a.out
vvp a.out +dir=stim_attn_rand
```

## software/

| Path | What |
|---|---|
| `transformer/vit.py`, `hw_attn.py` | ViT model; bit-exact integer model of the hardware attention core |
| `transformer/train_vit.py`, `run_all.sh` | Teacher → linear transfer → fine-tune → 4-bit QAT → eval |
| `transformer/gen_attn_stimulus.py` | Stimulus/expected files for one layer (`--out ../../hardware/sim`) |
| `transformer/attn_regression.py` | Runs the 18-case RTL regression (compile `compiled` from `filelist` first) |
| `transformer/ablate_attention.py` | No-attention / uniform-mixing / softmax ablations |
| `result/vit/` | Checkpoints and logs |
| `transformer_ext/` | Tasks where attention matters (rank sweep, hardware recipe, RTL check); see its README |
| `result/vit_ext/` | Their results (`summary.md`, per-run JSON and logs, `cifarpair64/rtl_check.log`) |

## Tasks where attention matters (`software/transformer_ext/`)

On CIFAR-10 attention adds only about 1.4 points, so we also tested tasks on which a model without attention fails
(report Table V):
- **CIFAR-pair:** two CIFAR-10 images side by side, labelled "same class?", with 64 tokens.
  - No attention: 51.57%. Softmax: 73.70%.
  - The 4-bit rank-8 hardware model reaches **75.56%**, and its heads pass the unchanged RTL testbench: **18 of 18 cases,
    144 heads, 0 mismatches**, 364 cycles each.
- **sCIFAR-16** (256 tokens): 53.02% for the hardware model, against 52.73% for softmax and 33.84% with no attention.
- **Where rank 8 falls short:** trained from scratch, it trails softmax by 3–4 points. On associative recall over 256 tokens
  it reaches 45.78%, against 99.99% at rank 32 (4 tiles, 4× the attention cycles, modelled).

Per-section run times and the hardware/software stack (Ryzen 5 7600X, RTX 3080 10 GB, WSL2 Ubuntu 24.04, PyTorch 2.11 +
CUDA 13.0, Icarus Verilog 13.0) are in `software/transformer_ext/README.md`.

```bash
cd software/transformer_ext
python rtl_check.py --task cifarpair64    # ~4 min; needs ../../hardware/sim/compiled (iverilog -g2005 -o compiled -c filelist)
bash run_all_ext.sh                       # everything, ~9.5 h on an RTX 3080; finished runs are skipped
```
