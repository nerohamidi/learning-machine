# Part 2 input frames

Provided by the course: `differential_input_batch.zip`, the **updated batch of 2026-11-23** ("all input activations
are unsigned 8-bit values"). Only `X0.txt` … `X3.txt` are kept (the zip's `.DS_Store` and `__MACOSX` metadata were dropped).
The zip's README.txt says:

- Each file contains 2,048 decimal integers, one per line.
- Tensor shape: [8, 16, 16] (C, H, W), channel-first, row-major.
- Input precision: unsigned 8-bit (0–255). Differential precision: signed 4-bit (−8 to 7).

| frame | min | max | mean |
|---|---|---|---|
| X0 | 32 | 224 | 125.13 |
| X1 | 26 | 231 | 125.05 |
| X2 | 28 | 228 | 125.23 |
| X3 | 28 | 229 | 125.18 |

ΔXi = Xi − X0 always lies in [−7, 7], so every value fits in signed 4 bits (0% saturation).
22–24% of the ΔXi values are zero.

(The first batch, used before 2026-12-05, was signed: each value was exactly 128 lower. So the ΔXi are the same in both
batches; X0's nibbles and the outputs Y0–Y3 are not.)
