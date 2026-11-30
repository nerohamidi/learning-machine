## Zero-guard gating: modelled energy (from toggle_mon counts)

Nominal BETA = 0.5 (flop clock event / data toggle), GAMMA = 4 (multiplier node toggles per product toggle); ranges sweep BETA in (0.25, 0.5, 1.0), GAMMA in (2, 4, 8). Calibrated so an ungated MAC of the dense random OS control costs 1/16 of a 16-bit MAC; SRAM at Eyeriss costs (6x a 16-bit MAC per 16 bits); DRAM excluded. "with guard" adds an upper bound for the guard flops (clocked and toggling once per MAC).

| workload | flow | zero MACs | array energy, nominal [range] | with guard, nominal [range] | on-chip energy (array+SRAM), nominal [range] | array share of on-chip energy |
|---|---|---|---|---|---|---|
| VGG f27 | WS | 87.5% | -13% [-21, -10] | -9% [-16, -6] | -0.5% [-0.7, -0.5] | 4% [2, 6] |
| VGG f24 | WS | 88.2% | -14% [-24, -11] | -10% [-19, -7] | -0.6% [-0.7, -0.5] | 4% [2, 6] |
| VGG f29 | WS | 79.9% | -14% [-23, -10] | -10% [-18, -7] | -0.6% [-0.7, -0.5] | 4% [2, 6] |
| VGG f27 | OS | 84.0% | -42% [-55, -23] | -28% [-43, -11] | -2.4% [-4.2, -0.9] | 6% [4, 8] |
| VGG f24 | OS | 84.0% | -46% [-61, -25] | -31% [-48, -12] | -1.8% [-3.3, -0.7] | 4% [3, 5] |
| VGG f29 | OS | 75.7% | -36% [-50, -19] | -24% [-38, -9] | -2.3% [-4.0, -1.0] | 6% [5, 8] |
| Part 2 delta frames | WS | 34.3% | -12% [-17, -9] | -8% [-13, -3] | -0.4% [-0.5, -0.3] | 3% [3, 3] |
| ViT attention, layer 0 | OS+WS | 44.9% | -14% [-14, -13] | -3% [-7, +3] | -0.5% [-0.7, -0.4] | 4% [3, 5] |
| Dense random (control) | OS | 0.0% | +0% [+0, +0] | +7% [+5, +10] | +0.0% [+0.0, +0.0] | 11% [11, 11] |

## Guarded SRAM fetch (guard bit per 32b xmem/wmem word, checked before the access)

Guard-bit access costed at 0.125 of a 32b word access (range 0.031..0.250). pmem (128b psums) is not guarded. "2x16b / 8x4b banks" = what narrower guarded banks would give on reads (estimate from the zero-field counts; not built). On-chip = array + SRAM; PE gating from the table above.

| workload | flow | xmem+wmem reads gated | writes gated | xmem+wmem share of SRAM energy | SRAM energy: word guard [flag range] | 2x16b banks | 8x4b banks | on-chip: PE gating only | fetch guard only | both |
|---|---|---|---|---|---|---|---|---|---|---|
| VGG f27 | WS | 47.7% | 0.0% | 19% | -5.5% [-7.3, -3.1] | -4.4% | +7.1% | -0.5% | -5.3% | -5.8% |
| VGG f24 | WS | 48.7% | 0.0% | 19% | -5.4% [-7.2, -3.1] | -4.2% | +6.9% | -0.6% | -5.2% | -5.8% |
| VGG f29 | WS | 45.5% | 0.3% | 19% | -5.1% [-6.9, -2.6] | -2.7% | +8.0% | -0.6% | -4.9% | -5.4% |
| VGG f27 | OS | 19.8% | 0.0% | 85% | -2.8% [-10.8, +7.8] | -0.6% | +53.7% | -2.4% | -2.6% | -5.0% |
| VGG f24 | OS | 16.2% | 16.2% | 100% | -3.7% [-13.0, +8.8] | +3.0% | +67.2% | -1.8% | -3.6% | -5.4% |
| VGG f29 | OS | 14.9% | 0.0% | 85% | +0.5% [-7.5, +11.1] | +3.3% | +53.4% | -2.3% | +0.4% | -1.9% |
| Part 2 delta frames | WS | 20.9% | 20.1% | 14% | -1.2% [-2.5, +0.6] | +0.6% | +9.5% | -0.4% | -1.1% | -1.5% |
| ViT attention, layer 0 | OS+WS | 0.1% | 1.5% | 25% | +3.1% [+0.7, +6.2] | +6.1% | +17.0% | -0.5% | +3.0% | +2.5% |
| Dense random (control) | OS | 0.0% | 0.0% | 89% | +11.1% [+2.8, +22.2] | +22.2% | +88.7% | +0.0% | +9.9% | +9.9% |
