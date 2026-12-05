## Zero skipping by addressing: RTL results (unchanged hardware/verilog, new address generators)

160 runs PASS (bit-exact against out_otile*.txt), 0 fail. Mutation runs (must FAIL): img0_f24_perm_mut2 → FAIL, img0_f27_mut2 → FAIL, os_img0_f24_mut1 → FAIL, os_img0_f27_mut1 → FAIL.

Means over the images that ran (f27: 10, f24/f29: 5 CIFAR-10 test images). Energy = array (toggle model) + SRAM, 16b-MAC units, guard bit 0.125 x a 32b access [range 0.031..0.250].

| flow | layer | addressing | images | total cycles | MACs issued | xmem+wmem accesses | pmem accesses | array energy | SRAM energy | on-chip energy [guard-bit range] |
|---|---|---|---|---|---|---|---|---|---|---|
| WS | f27 | today, zg=0 | 10 | 1,115 | 20,736 | 461 | 484 | 1,256 | 28,764 | 30,020 |
| WS | f27 | today, zg=1 (PE gating + word guard) | 10 | +0.0% | +0.0% | +0.0% | +0.0% | -14.6% | -5.1% | -5.5% [-7.3, -3.2] |
| WS | f27 | window, pad skip (no flags) | 10 | -24.0% | -69.1% | -48.6% | -55.4% | -34.6% | -54.1% | -53.3% [-53.3, -53.3] |
| WS | f27 | window, zero skip | 10 | -24.1% | -69.3% | -48.7% | -55.6% | -34.7% | -53.4% | -52.6% [-53.3, -51.8] |
| WS | f24 | today, zg=0 | 5 | 35,463 | 663,552 | 14,969 | 15,984 | 38,009 | 946,860 | 984,869 |
| WS | f24 | today, zg=1 (PE gating + word guard) | 5 | +0.0% | +0.0% | +0.0% | +0.0% | -14.1% | -5.7% | -6.1% [-7.8, -3.8] |
| WS | f24 | window, pad skip (no flags) | 5 | -24.2% | -69.1% | -47.9% | -53.7% | -33.8% | -52.6% | -51.8% [-51.8, -51.8] |
| WS | f24 | window, zero skip | 5 | -26.3% | -72.8% | -50.5% | -58.5% | -35.6% | -56.1% | -55.3% [-55.9, -54.4] |
| WS | f24 (regrouped channels) | today, zg=0 | 5 | 35,463 | 663,552 | 14,969 | 15,984 | 37,872 | 946,860 | 984,732 |
| WS | f24 (regrouped channels) | today, zg=1 (PE gating + word guard) | 5 | +0.0% | +0.0% | +0.0% | +0.0% | -14.1% | -6.2% | -6.5% [-8.2, -4.2] |
| WS | f24 (regrouped channels) | window, pad skip (no flags) | 5 | -24.2% | -69.1% | -47.9% | -53.7% | -33.8% | -52.6% | -51.8% [-51.8, -51.8] |
| WS | f24 (regrouped channels) | window, zero skip | 5 | -27.7% | -75.1% | -52.0% | -61.4% | -36.5% | -58.7% | -57.9% [-58.5, -57.0] |
| WS | f29 | today, zg=0 | 5 | 67,580 | 1,327,104 | 29,945 | 30,976 | 76,918 | 1,846,188 | 1,923,106 |
| WS | f29 | today, zg=1 (PE gating + word guard) | 5 | +0.0% | +0.0% | +0.0% | +0.0% | -13.8% | -5.1% | -5.4% [-7.2, -3.1] |
| WS | f29 | window, pad skip (no flags) | 5 | -25.4% | -69.1% | -47.9% | -55.4% | -34.4% | -53.9% | -53.1% [-53.1, -53.1] |
| WS | f29 | window, zero skip | 5 | -25.4% | -69.1% | -47.9% | -55.4% | -34.4% | -53.0% | -52.3% [-52.9, -51.4] |
| OS | f27 | today, zg=0 | 10 | 437 | 9,216 | 361 | 16 | 370 | 5,100 | 5,470 |
| OS | f27 | today, zg=1 (PE gating + word guard) | 10 | +0.0% | +0.0% | +0.0% | +0.0% | -28.4% | +3.0% | +0.9% [-6.6, +10.8] |
| OS | f27 | step skip | 10 | -7.4% | -22.5% | -18.0% | +0.0% | -31.5% | -4.6% | -6.4% [-13.9, +3.5] |
| OS | f24 | today, zg=0 | 5 | 13,922 | 294,912 | 18,432 | 16 | 8,760 | 221,952 | 230,712 |
| OS | f24 | today, zg=1 (PE gating + word guard) | 5 | +0.0% | +0.0% | +0.0% | +0.0% | -49.1% | -6.7% | -8.3% [-17.3, +3.7] |
| OS | f24 | step skip | 5 | -12.7% | -38.4% | -19.2% | +0.0% | -55.3% | -6.7% | -8.5% [-17.5, +3.5] |
| OS | f29 | today, zg=0 | 5 | 17,762 | 589,824 | 23,041 | 1,024 | 22,407 | 325,644 | 348,051 |
| OS | f29 | today, zg=1 (PE gating + word guard) | 5 | +0.0% | +0.0% | +0.0% | +0.0% | -35.3% | -0.6% | -2.8% [-10.2, +7.1] |
| OS | f29 | step skip | 5 | -17.1% | -32.9% | -26.3% | +0.0% | -38.8% | -11.7% | -13.5% [-20.9, -3.6] |

f24 window zero skip, regrouped vs original channel order (same 5 images): MACs issued -8.2%.
