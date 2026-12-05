## Zero skipping by addressing: RTL results (unchanged hardware/verilog, new address generators)

25 runs PASS (bit-exact against out_otile*.txt), 0 fail. Mutation runs (must FAIL): .

Means over the images that ran (f27: 10, f24/f29: 5 CIFAR-10 test images). Energy = array (toggle model) + SRAM, 16b-MAC units, guard bit 0.125 x a 32b access [range 0.031..0.250].

| flow | layer | addressing | images | total cycles | MACs issued | xmem+wmem accesses | pmem accesses | array energy | SRAM energy | on-chip energy [guard-bit range] |
|---|---|---|---|---|---|---|---|---|---|---|
| WS | f27 | today, zg=0 | 1 | 1,115 | 20,736 | 461 | 484 | 1,200 | 28,764 | 29,964 |
| WS | f27 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -13.4% | -5.5% | -5.8% [-7.5, -3.5] |
| WS | f27 | window, pad skip (no flags) | 1 | -24.0% | -69.1% | -48.6% | -55.4% | -34.0% | -54.1% | -53.3% [-53.3, -53.3] |
| WS | f27 | window, zero skip | 1 | -25.1% | -71.0% | -49.9% | -57.9% | -34.9% | -55.5% | -54.6% [-55.3, -53.8] |
| WS | f24 | today, zg=0 | 1 | 35,463 | 663,552 | 14,969 | 15,984 | 38,394 | 946,860 | 985,254 |
| WS | f24 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -14.4% | -5.4% | -5.8% [-7.5, -3.5] |
| WS | f24 | window, pad skip (no flags) | 1 | -24.2% | -69.1% | -47.9% | -53.7% | -34.1% | -52.6% | -51.8% [-51.8, -51.8] |
| WS | f24 | window, zero skip | 1 | -25.5% | -71.5% | -49.5% | -56.7% | -35.2% | -54.4% | -53.7% [-54.3, -52.9] |
| WS | f24 (regrouped channels) | today, zg=0 | 1 | 35,463 | 663,552 | 14,969 | 15,984 | 38,308 | 946,860 | 985,168 |
| WS | f24 (regrouped channels) | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -14.4% | -6.0% | -6.4% [-8.1, -4.1] |
| WS | f24 (regrouped channels) | window, pad skip (no flags) | 1 | -24.2% | -69.1% | -47.9% | -53.7% | -34.0% | -52.6% | -51.8% [-51.8, -51.8] |
| WS | f24 (regrouped channels) | window, zero skip | 1 | -27.3% | -74.5% | -51.6% | -60.6% | -36.4% | -58.0% | -57.2% [-57.8, -56.4] |
| WS | f29 | today, zg=0 | 1 | 67,580 | 1,327,104 | 29,945 | 30,976 | 76,046 | 1,846,188 | 1,922,234 |
| WS | f29 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -14.1% | -5.1% | -5.4% [-7.2, -3.1] |
| WS | f29 | window, pad skip (no flags) | 1 | -25.4% | -69.1% | -47.9% | -55.4% | -34.1% | -53.9% | -53.1% [-53.1, -53.1] |
| WS | f29 | window, zero skip | 1 | -25.4% | -69.1% | -47.9% | -55.4% | -34.1% | -53.0% | -52.3% [-52.9, -51.4] |
| OS | f27 | today, zg=0 | 1 | 437 | 9,216 | 361 | 16 | 302 | 5,100 | 5,402 |
| OS | f27 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -42.1% | -2.8% | -5.0% [-12.5, +5.0] |
| OS | f27 | step skip | 1 | -13.0% | -39.6% | -31.6% | +0.0% | -48.7% | -16.2% | -18.0% [-25.5, -8.0] |
| OS | f24 | today, zg=0 | 1 | 13,922 | 294,912 | 18,432 | 16 | 9,083 | 221,952 | 231,035 |
| OS | f24 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -46.4% | -3.7% | -5.4% [-14.4, +6.6] |
| OS | f24 | step skip | 1 | -10.7% | -32.4% | -16.2% | +0.0% | -51.4% | -3.7% | -5.6% [-14.5, +6.4] |
| OS | f29 | today, zg=0 | 1 | 17,762 | 589,824 | 23,041 | 1,024 | 22,035 | 325,644 | 347,679 |
| OS | f29 | today, zg=1 (PE gating + word guard) | 1 | +0.0% | +0.0% | +0.0% | +0.0% | -36.4% | +0.5% | -1.9% [-9.3, +8.1] |
| OS | f29 | step skip | 1 | -15.5% | -29.9% | -23.9% | +0.0% | -39.7% | -9.7% | -11.6% [-19.0, -1.6] |

f24 window zero skip, regrouped vs original channel order (same 1 images): MACs issued -10.6%.
