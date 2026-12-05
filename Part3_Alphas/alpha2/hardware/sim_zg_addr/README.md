# Zero skipping by addressing (alpha 2 extension)

Zero-guard gating saves little (report, Sec. "Alpha 2"): in WS, 93–100 % of the SRAM words the guard bit skipped were
zero *padding*, and a guard only saves the read, not the cycle. Here the **address generator** does the skipping, so a
skipped position costs no read, no MAC cycle and no partial-sum write. `../verilog` (the core) is unchanged.

| Scheme | What is skipped | Needs guard bits? |
|---|---|---|
| WS window, pad skip | for kernel offset (dy, dx), stream only the outputs whose input lies inside the map (a rectangle known in advance) | no |
| WS window, zero skip | also positions whose 8-channel activation word is all zero | yes (xmem) |
| WS channel regrouping | static input-channel permutation (profiled on training images) so zeros share words; weights permuted the same way | — |
| OS step skip | a reduction step whose activation word or weight word is all zero (adds 0 to all 64 accumulators) | yes (xmem, wmem) |

## The generator in RTL (`rtl/`)
| File | What |
|---|---|
| `zg_addr_gen.v` | one scanner for both dataflows. Stage 1 (the only loop): W "dead" bits ahead, priority encoder picks the first live candidate, read pointer advances (up to W dead candidates per cycle). Stage 2: xmem/wmem address and output index (o = o0 + (a − a0) − 2 × row starts passed). |
| `zg_fbuf.v` | circular buffer of dead bits per SRAM, filled one W-bit guard group per cycle; padding / row-start / end bits are computed per group when it is fetched, so no column arithmetic is in the loop |
| `guard_file.v` | guard bits (2048 × 1 per SRAM, same content as `core.v`'s `xz`/`wz`), banked so one aligned W-bit group is read per cycle |
| `zg_list_ram.v` | WS prescan list, 2 × 64 × 22 bits (one M9K): the generator scans pass k+1 while pass k runs, so its bubbles are hidden and a pass with nothing left to compute is skipped (prefetch only) |
| `zag_top.v`, `corelet_zag.v` | FPGA fit tops (generator + guard files + list; and that beside the unchanged corelet) |

## Results
**FPGA** (`fpga/`, reports in `fpga/reports/`; same virtual-pin, register-to-register method as `Part4_docs/fpga/reports_vpin`):

| Design | LEs | Registers | Memory bits | Fmax (slow, 100 °C) |
|---|---|---|---|---|
| generator + guard files + list, W = 4 / 8 / 16 | 1,360 / 2,121 / 3,606 | 368 / 482 / 608 | 6,912 | 105.7 / 87.8 / 78.0 MHz |
| **corelet + generator, W = 8** | 30,232 | 16,374 | 6,912 | **80.14 MHz** (worst path inside the corelet) |
| corelet alone | 27,729 | 15,678 | 0 | 80.54 MHz |

**Cycles and energy** (change vs. no gating; cycles from RTL with the RTL generator at W = 8, on-chip energy = array toggle model +
SRAM access counts at Eyeriss costs, as `../../software/scripts/zg_energy_model.py`; 10 images for f27, 5 for f24/f29,
`results_full/summary_rtl.md`):

| Layer | WS guard (energy) | WS window + zero skip: cycles / energy | OS guard (energy) | OS step skip: cycles / energy |
|---|---|---|---|---|
| f27 | −5.5 % | −22.8 % / −52.1 % | +0.9 % | −5.9 % / −6.4 % |
| f24 | −6.1 % | −26.3 % / −54.7 % (regrouped −27.6 % / −57.3 %) | −8.3 % | −11.9 % / −8.5 % |
| f29 | −5.4 % | −25.4 % / −51.7 % | −2.8 % | −14.1 % / −13.5 % |

The WS energy is flattered by these 4×4 maps (padding = 56 % of the stored map) and by the testbench storing raw psums.
Whole network (model, all 12 conv layers, 1000 test images, Part 2 stream accumulation, per-layer WS/OS pick;
`../../software/results/zg_addr/zg_addr_study.md`): word guard −4.5 % energy / 0 % cycles; window + step skip −17.3 % / −38.1 %;
with channel regrouping −25.4 % / −42.7 %.

Against the ideal testbench address lists, the RTL generator costs WS ≈ 15 cycles once per layer (the first prescan) and
OS +0.9 to +3.6 % cycles (runs of more than W dead steps; tiles after a weight reload cannot be prestarted).

**Verification**
| Test | Result |
|---|---|
| 10 (f27) / 5 (f24, f29, regrouped f24) CIFAR-10 images, WS pad + zero skip, OS step skip, W = 4/8/16 (`results_full/`) | 160/160 bit-exact; every RTL address list equals the reference list; every guard-group read equals `core.v`'s `xz`/`wz` |
| 99 random-data layers (`stim_rand/`): 0/50/90/100 % zeros, whole-word zeros, H = 2/4/6, 8–256 channels (OS chunked), zero weight words at OS tile/chunk edges | 99/99 bit-exact |
| mutation runs (one issue dropped, WS and OS) | 4/4 FAIL as required |
| `tb_gen_rand.v`: generator vs. a reference model, random sizes/offsets/bases, guard rewrites, random hold, back-to-back passes; W = 4/8/16 × 3 seeds × 20,000 passes | 9/9 PASS; 4/4 generator mutants FAIL |

Bugs the stress test found: (1) a WS pass with nothing to issue still loaded its weights without executing, which corrupted
the next pass (fixed in `core_tb_win.v`; never occurred with real images, so the image results stand); (2) a reference-list
race in the OS testbench (testbench only).

## Files and how to run
| File | What |
|---|---|
| `core_tb_win.v`, `core_tb_os_skip.v` | testbench address lists (`+addr=0/1/2`, `+skip=0/1`, `+zg`), the reference |
| `core_tb_win_rtl.v`, `core_tb_os_rtl.v` | the same layers with addresses from `rtl/` (`-P<top>.GW=..` for W) |
| `tb_gen_rand.v`, `run_gen_rand.sh` | randomized unit test of the generator + mutants |
| `run_zg_addr.sh` | everything on image 0 (stimulus in `../sim/stim_f*`, `../sim/stim_os_f*`, `stim_f24_perm/`) + random layers + mutations |
| `summarize_ext.py`, `summarize_rtl.py` | tables → `summary_ext.md`, `summary_rtl.md` (image 0); `results_full/` = the 10/5-image runs |
| `fpga/run_flow_zag.tcl`, `sta_regreg_zag.tcl` | `quartus_sh -t run_flow_zag.tcl zag_top 8` (or `corelet_zag 8`), then `quartus_sta -t sta_regreg_zag.tcl zag_top_w8` |

```bash
cd Part3_Alphas/alpha2/hardware/sim_zg_addr
./run_zg_addr.sh 3            # ~40 min; add "resume" to skip finished runs
python3 summarize_ext.py > summary_ext.md; python3 summarize_rtl.py > summary_rtl.md
./run_gen_rand.sh 2           # ~20 min
```
Software (`../../software/scripts/`): `zg_addr_study.py` (network model, ~1 min on CPU, needs the Part 1 checkpoint),
`permute_stim.py` (builds `stim_f24_perm/` from `../sim/stim_f24`), `gen_rand_stim.py` (random layers, numpy only).
Not covered: gate-level energy (energy is modelled), maps larger than 4×4 in RTL, Part 2 stream accumulation in RTL.
