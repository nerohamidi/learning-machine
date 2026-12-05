## Matrix products measured in RTL vs the cycle model

Compute cycles (stream, drain and write-back; DRAM-to-L1 loads listed separately). Random 4-bit operands; every output checked.

| product | M×K×N | dataflow | measured | model | error | DRAM→L1 cycles | outputs |
|---|---|---|---|---|---|---|---|
| qkT_n64 | 64×8×64 | WS | 976 | 976 | +0.0% | 74 | PASS |
| pv_n64 | 64×64×8 | OS | 744 | 744 | +0.0% | 585 | PASS |
| qkv_n64 | 64×128×184 | OS | 28,888 | 28,888 | +0.0% | 5,031 | PASS |
| proj_n64 | 64×56×128 | OS | 10,880 | 10,880 | +0.0% | 1,368 | PASS |
| fc1_n64 | 64×128×256 | OS | 40,192 | 40,192 | +0.0% | 6,192 | PASS |
| fc2_n64 | 64×256×128 | OS | 36,480 | 36,480 | +0.0% | 6,168 | PASS |
| qkT_n256 | 256×8×256 | WS | 10,048 | 10,048 | +0.0% | 2,128 | PASS |
| pv_n256 | 256×256×8 | OS | 9,120 | 9,120 | +0.0% | 8,481 | PASS |
| qkv_n256 | 256×128×184 | OS | 115,552 | 115,552 | +0.0% | 97,911 | PASS |
| proj_n256 | 256×56×128 | OS | 43,520 | 43,520 | +0.0% | 8,208 | PASS |
| fc1_n256 | 256×128×256 | OS | 160,768 | 160,768 | +0.0% | 136,224 | PASS |
| fc2_n256 | 256×256×128 | OS | 145,920 | 145,920 | +0.0% | 135,696 | PASS |

## Attention per head and per ViT block (8 heads), from measured cycles

Softmax is charged only its two matrix products (QKᵀ, PV): its exp/max/sum/divide passes are not built, so the softmax numbers are lower bounds. The model adds 3·N·N/8 cycles for those passes.

| N | linear head | softmax head ≥ (QKᵀ + PV) | head ratio ≥ | block GEMMs | block, linear | block, softmax ≥ | block ratio ≥ |
|---|---|---|---|---|---|---|---|
| 64 | 364 (measured) | 1,720 | 4.7× | 116,440 | 119,352 | 130,200 | 1.09× |
| 256 | 940 (model) | 19,168 | 20.4× | 465,760 | 473,280 | 619,104 | 1.31× |
