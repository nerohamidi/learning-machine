# Part 2 corelet RTL used for the FPGA runs

The corelet-side files of Part 2 as they stood when Part 2 was finished (Nov 21, 2026), before the alphas were added.
`../reports_p2` (Quartus 19.1) and `../reports_vpin_p2` were fitted from exactly these files, as were the archived 20.1
runs. `Part2_Diff_Processing/verilog` holds the final RTL, which adds the alpha features (idle in Part 2), so fitting it
gives the final-design numbers instead.

```bash
cd Part4_docs/fpga
RTL=rtl_part2 quartus_sh -t run_flow.tcl          # Part 2 corelet with Quartus 19.1
```
