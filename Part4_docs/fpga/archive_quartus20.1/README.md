# Required-part FPGA runs with Quartus Prime Lite 20.1 (archived)

The first FPGA runs of the required parts (Nov 21-30, 2026) used Quartus Prime Lite 20.1.0 Build 711, before we had
19.1. On Dec 11 we reran them with Quartus Prime Lite 19.1.0 Build 670, the version the spec names; those results are in
`../reports`, `../reports_p2`, `../reports_vpin_p1` and `../reports_vpin_p2`. Same RTL, flow scripts and settings
(Part 2 RTL: `../rtl_part2/`). The poster and the progress report show these 20.1 numbers.

| Run | Archived folder (20.1) | 20.1 result | 19.1 result (current) |
|---|---|---|---|
| Part 1, Fmax / power at Fmax | `reports/` | 75.34 MHz, 462.96 mW, 17,326 LEs | 75.55 MHz, 474.54 mW, 17,280 LEs |
| Part 2, Fmax / power at Fmax | `reports_p2/` | 68.34 MHz, 588.95 mW, 29,686 LEs | 68.64 MHz, 581.83 mW, 29,872 LEs |
| Part 1, register-to-register (virtual pins) | `reports_vpin_p1/` | 123.32 MHz, 17,419 LEs | 119.67 MHz, 17,414 LEs |
| Part 2, register-to-register (virtual pins) | `reports_vpin_p2/` | 111.68 MHz, 29,570 LEs | 104.19 MHz, 29,698 LEs |

Also kept: the 20.1 Part 1 project files (`corelet.qpf`, `corelet.qsf`) and its Fmax clock file (`corelet_fmax.sdc`, 13.28 ns).
The final (+alpha) design's runs are not required parts and stay on 20.1 in `../reports_alpha`, `../reports_vpin`,
`../reports_vpin_noos`.
