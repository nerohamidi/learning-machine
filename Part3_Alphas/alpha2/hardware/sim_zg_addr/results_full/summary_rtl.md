## Zero skipping by addressing: RTL address generator (rtl/zg_addr_gen.v) driving the unchanged core

160 runs PASS (bit-exact outputs, issue stream identical to the testbench reference list in every pass, every guard-group read equal to core.v's xz/wz), 0 fail. Mutation runs (must FAIL): img0_f24_mut1_w8 → FAIL, img0_f27_mut2_w8 → FAIL, os_img0_f27_mut1_w8 → FAIL, os_img0_f29_mut1_w8 → FAIL.

Random-data stress (stim_rand/, W = 8): 99/99 runs PASS; WS passes with nothing to issue (skipped, prefetch only): 481.

Changes vs today with zg = 0 (same images; f27: 10, f24/f29: 5). "ideal" = the testbench address list of sim_zg_addr_ext (no bubbles, no priming); "RTL" = this generator. WS: the generator prescans the next pass into the issue list while the current pass runs, so its bubbles are hidden; the only exposed cost is the first prescan of a layer (about 15 cycles). OS: issues go straight to the SRAMs, so bubbles cost cycles. Energy as in summary_ext.md, guard bit 0.125 x a 32b access per flag bit read.

| flow | layer | scheme | W | total cycles: ideal | RTL | RTL vs ideal | generator cycles without an issue, per run (WS: hidden) | on-chip energy: ideal | RTL |
|---|---|---|---|---|---|---|---|---|---|
| WS | f27 | window, pad skip | 8 | -24.0% | -22.7% | +1.8% | 36 | -53.3% | -53.3% |
| WS | f27 | window, zero skip | 4 | -24.1% | -22.8% | +1.8% | 36 | -52.6% | -52.3% |
| WS | f27 | window, zero skip | 8 | -24.1% | -22.8% | +1.8% | 36 | -52.6% | -52.1% |
| WS | f27 | window, zero skip | 16 | -24.1% | -22.8% | +1.8% | 36 | -52.6% | -51.8% |
| WS | f24 | window, pad skip | 8 | -24.2% | -24.1% | +0.1% | 1,152 | -51.8% | -51.8% |
| WS | f24 | window, zero skip | 4 | -26.3% | -26.3% | +0.1% | 1,301 | -55.3% | -54.8% |
| WS | f24 | window, zero skip | 8 | -26.3% | -26.3% | +0.1% | 1,176 | -55.3% | -54.7% |
| WS | f24 | window, zero skip | 16 | -26.3% | -26.3% | +0.1% | 1,162 | -55.3% | -54.3% |
| WS | f24 (regrouped) | window, pad skip | 8 | -24.2% | -24.1% | +0.1% | 1,152 | -51.8% | -51.8% |
| WS | f24 (regrouped) | window, zero skip | 4 | -27.7% | -27.6% | +0.1% | 1,379 | -57.9% | -57.4% |
| WS | f24 (regrouped) | window, zero skip | 8 | -27.7% | -27.6% | +0.0% | 1,192 | -57.9% | -57.3% |
| WS | f24 (regrouped) | window, zero skip | 16 | -27.7% | -27.6% | +0.0% | 1,170 | -57.9% | -56.9% |
| WS | f29 | window, pad skip | 8 | -25.4% | -25.4% | +0.0% | 2,304 | -53.1% | -53.1% |
| WS | f29 | window, zero skip | 4 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.8% |
| WS | f29 | window, zero skip | 8 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.7% |
| WS | f29 | window, zero skip | 16 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.3% |
| OS | f27 | step skip | 4 | -7.4% | -5.3% | +2.3% | 8 | -6.4% | -6.4% |
| OS | f27 | step skip | 8 | -7.4% | -5.9% | +1.6% | 6 | -6.4% | -6.4% |
| OS | f27 | step skip | 16 | -7.4% | -6.2% | +1.3% | 4 | -6.4% | -5.6% |
| OS | f24 | step skip | 4 | -12.7% | -10.5% | +2.5% | 301 | -8.5% | -8.5% |
| OS | f24 | step skip | 8 | -12.7% | -11.9% | +0.9% | 106 | -8.5% | -8.5% |
| OS | f24 | step skip | 16 | -12.7% | -12.4% | +0.3% | 35 | -8.5% | -8.5% |
| OS | f29 | step skip | 4 | -17.1% | -12.5% | +5.6% | 768 | -13.5% | -13.5% |
| OS | f29 | step skip | 8 | -17.1% | -14.1% | +3.6% | 474 | -13.5% | -13.5% |
| OS | f29 | step skip | 16 | -17.1% | -15.2% | +2.3% | 282 | -13.5% | -12.6% |
