# Attention-needing tasks: softmax vs low-rank linear attention vs no attention

Best test accuracy (%) over training; mean ± std over seeds where n > 1. `linear r=8` is the hardware head (vit.Block, d_qk = 8, d_v = 7, 8 heads); r = 16/32/64 are the same block with a wider ReLU feature map (rank of each head's N×N attention matrix ≤ r). Chance: CIFAR-pair / Pathfinder 50%, sCIFAR-16 10%, MQAR 1.6%.

| task (N) | softmax | linear r=8 (HW) | linear r=16 | linear r=32 | linear r=64 | no attention |
|---|---|---|---|---|---|---|
| cifar10 (64), from ../transformer ablation | 83.25 | (82.93 via transfer) | – | – | – | 81.89 |
| cifarpair64 (64) | 73.69 | 70.40 | – | 73.48 | – | 51.57 |
| cifarpair (128) | 74.20 ± 0.89 (n=3) | 71.07 ± 0.97 (n=3) | 74.54 | 75.44 | 74.69 | 51.41 ± 0.20 (n=3) |
| scifar16 (256) | 52.73 | 49.03 | 51.71 | 52.07 | 50.68 | 33.84 |
| mqar64n128k256 (128) | 100.00 | 99.85 | 100.00 | 100.00 | 100.00 | 1.58 |
| mqar128n256k512 (256) | 100.00 | 45.78 | – | 99.99 | – | 1.59 |
| pathfinder (64), dropped | ≈50 (chance, 50 of 100 ep) | – | – | – | – | – |

## Hardware recipe on the new tasks (rank 8, seed 0)

softmax teacher → swap → attention transfer (W_q, W_k) → finetune (CE+KD) → 4-bit QAT → bit-exact core (`hw_attn.attn_core`, the RTL reference model).

| task | teacher_softmax | swap_to_linear_no_training | after_attention_transfer | linear_float_finetuned | linear_4bit_fakequant | linear_4bit_hw_exact | mean cos (transfer) |
|---|---|---|---|---|---|---|---|
| cifarpair64 | 73.70 | 60.75 | 72.86 | 74.98 | 75.59 | 75.56 | 0.957 |
| cifarpair | 75.24 | 66.93 | 73.10 | 76.67 | 76.64 | 76.59 | 0.956 |
| scifar16 | 52.73 | 15.62 | 50.25 | 53.97 | 53.33 | 53.02 | 0.953 |
| mqar64n128k256 | 100.00 | 2.25 | 3.66 | 88.22 | 98.79 | 98.82 | 0.901 |

RTL (unchanged core_tb_attn, cifarpair64 4-bit model, rtl_check.py): **18/18 (layer, example) cases pass, 8 heads each** (S, S8 words, outputs + normaliser checked per head).

## Cost per head on the 8x8 array (cycles; model extrapolated from the measured rank-8 core)

| N | linear r=8 | r=16 | r=32 | r=64 | softmax |
|---|---|---|---|---|---|
| 64 | 364 | 726 | 1,450 | 2,898 | 3,256 |
| 128 | 556 | 1,110 | 2,218 | 4,434 | 11,632 |
| 256 | 940 | 1,878 | 3,754 | 7,506 | 43,744 |
