## Zero skipping by addressing: RTL address generator (rtl/zg_addr_gen.v) driving the unchanged core

25 runs PASS (bit-exact outputs, issue stream identical to the testbench reference list in every pass, every guard-group read equal to core.v's xz/wz), 0 fail. Mutation runs (must FAIL): img0_f24_mut1_w8 → FAIL, img0_f27_mut2_w8 → FAIL, os_img0_f27_mut1_w8 → FAIL, os_img0_f29_mut1_w8 → FAIL.

Random-data stress (stim_rand/, W = 8): 99/99 runs PASS; WS passes with nothing to issue (skipped, prefetch only): 481.

Changes vs today with zg = 0 (same images; f27: 10, f24/f29: 5). "ideal" = the testbench address list of core_tb_win.v / core_tb_os_skip.v (no bubbles, no priming); "RTL" = this generator. WS: the generator prescans the next pass into the issue list while the current pass runs, so its bubbles are hidden; the only exposed cost is the first prescan of a layer (about 15 cycles). OS: issues go straight to the SRAMs, so bubbles cost cycles. Energy as in summary_ext.md, guard bit 0.125 x a 32b access per flag bit read.

| flow | layer | scheme | W | total cycles: ideal | RTL | RTL vs ideal | generator cycles without an issue, per run (WS: hidden) | on-chip energy: ideal | RTL |
|---|---|---|---|---|---|---|---|---|---|
| WS | f27 | window, pad skip | 8 | -24.0% | -22.7% | +1.8% | 36 | -53.3% | -53.3% |
| WS | f27 | window, zero skip | 4 | -25.1% | -23.8% | +1.8% | 39 | -54.6% | -54.2% |
| WS | f27 | window, zero skip | 8 | -25.1% | -23.9% | +1.7% | 36 | -54.6% | -54.1% |
| WS | f27 | window, zero skip | 16 | -25.1% | -23.9% | +1.7% | 36 | -54.6% | -53.7% |
| WS | f24 | window, pad skip | 8 | -24.2% | -24.1% | +0.1% | 1,152 | -51.8% | -51.8% |
| WS | f24 | window, zero skip | 4 | -25.5% | -25.5% | +0.1% | 1,230 | -53.7% | -53.3% |
| WS | f24 | window, zero skip | 8 | -25.5% | -25.5% | +0.1% | 1,168 | -53.7% | -53.1% |
| WS | f24 | window, zero skip | 16 | -25.5% | -25.5% | +0.1% | 1,164 | -53.7% | -52.7% |
| WS | f24 (regrouped) | window, pad skip | 8 | -24.2% | -24.1% | +0.1% | 1,152 | -51.8% | -51.8% |
| WS | f24 (regrouped) | window, zero skip | 4 | -27.3% | -27.3% | +0.0% | 1,361 | -57.2% | -56.8% |
| WS | f24 (regrouped) | window, zero skip | 8 | -27.3% | -27.3% | +0.0% | 1,178 | -57.2% | -56.6% |
| WS | f24 (regrouped) | window, zero skip | 16 | -27.3% | -27.3% | +0.0% | 1,160 | -57.2% | -56.2% |
| WS | f29 | window, pad skip | 8 | -25.4% | -25.4% | +0.0% | 2,304 | -53.1% | -53.1% |
| WS | f29 | window, zero skip | 4 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.8% |
| WS | f29 | window, zero skip | 8 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.7% |
| WS | f29 | window, zero skip | 16 | -25.4% | -25.4% | +0.0% | 2,304 | -52.3% | -51.3% |
| OS | f27 | step skip | 4 | -13.0% | -9.6% | +3.9% | 14 | -18.0% | -18.0% |
| OS | f27 | step skip | 8 | -13.0% | -11.0% | +2.4% | 8 | -18.0% | -18.0% |
| OS | f27 | step skip | 16 | -13.0% | -11.7% | +1.6% | 5 | -18.0% | -17.1% |
| OS | f24 | step skip | 4 | -10.7% | -9.0% | +1.9% | 229 | -5.6% | -5.6% |
| OS | f24 | step skip | 8 | -10.7% | -10.2% | +0.6% | 74 | -5.6% | -5.6% |
| OS | f24 | step skip | 16 | -10.7% | -10.5% | +0.3% | 30 | -5.6% | -5.6% |
| OS | f29 | step skip | 4 | -15.5% | -11.5% | +4.7% | 640 | -11.6% | -11.6% |
| OS | f29 | step skip | 8 | -15.5% | -12.6% | +3.4% | 448 | -11.6% | -11.6% |
| OS | f29 | step skip | 16 | -15.5% | -13.3% | +2.6% | 320 | -11.6% | -10.7% |
