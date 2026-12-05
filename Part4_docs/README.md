# Part 4: Documents

| Folder | What | Build |
|---|---|---|
| `report/` | Final report (`report.pdf`, IEEE conference format, 5 pages), figures and figure scripts | `latexmk -pdf report.tex` |
| `report/archive_neurips_report/` | Earlier report (NeurIPS style, 6 pages), the version presented with the poster; self-contained | `latexmk -pdf report.tex` |
| `poster/` | Poster (`poster.pdf`, beamerposter 36×27 in; uses `../report/figs/`) | `latexmk -pdf poster.tex` |
| `progress_report/` | Final progress report: status of every step and the three alphas | `latexmk -pdf progress_report.tex` |
| `fpga/` | FPGA report (Part 1 Step 5): Quartus flow scripts and timing/power reports for Part 1, Part 2 and the final design, plus core-only (virtual-pin) register-to-register Fmax for each | see `fpga/README.md` |
| `presentation/` | Presentation plan: speaking turns, script, Q&A prep (lecture slide images not included) | `latexmk -pdf presentation_plan.tex` |
| `instructions.md` | Project spec | |
| `alternative_presentation_plan/` | The team's timed six-turn script with Q&A prep | `latexmk -pdf presentation_plan_simple.tex` |

The figure scripts in `report/scripts/` read results from the Part folders (training log, VCDs, alpha models, gate-level power).
The poster was presented with the earlier report and is kept as presented; the final report adds measurements the poster
does not have (gate-level power, matrix-product cycle sweep, virtual-pin Fmax).
