# Part 4: Documents

| Folder | What | Build |
|---|---|---|
| `report/` | Current report draft: `report_v3.1.pdf` (IEEE conference format, 5 pages), with GTKWave figures from the RTL testbenches; figures in `figs/`, figure scripts in `scripts/` | `latexmk -pdf report_v3.1.tex` |
| `report/waves/` | The simulation dumps behind the GTKWave figures (`vcd/`, git-ignored, kept locally), their logs, the GTKWave views (`gtkw/`), and how each was made (`README.md`): check it before re-running a simulation | see `waves/README.md` |
| `report/archived_reports/` | Earlier versions: `report_v1` (IEEE, 6 pp), `report_v2` (5 pp, plots for tables), `report_v3` (6 pp; v3.1 drops its training curve, zero-skip waveforms and zero-skip sweep), `neurips_report/` (the version presented with the poster; self-contained) | `latexmk -pdf <name>.tex` there |
| `poster/` | Poster (`poster.pdf`, beamerposter 36×27 in; uses `../report/figs/`) | `latexmk -pdf poster.tex` |
| `progress_report/` | Final progress report: status of every step and the three alphas | `latexmk -pdf progress_report.tex` |
| `fpga/` | FPGA report (Part 1 Step 5): Quartus flow scripts and timing/power reports for Part 1, Part 2 and the final design, plus core-only (virtual-pin) register-to-register Fmax for each | see `fpga/README.md` |
| `presentation/` | Presentation plan: speaking turns, script, Q&A prep (lecture slide images not included) | `latexmk -pdf presentation_plan.tex` |
| `instructions.md` | Project spec | |
| `alternative_presentation_plan/` | The team's timed six-turn script with Q&A prep | `latexmk -pdf presentation_plan_simple.tex` |

The figure scripts in `report/scripts/` read results from the Part folders (training log, VCDs, alpha models, gate-level power).
The poster was presented with the earlier report and is kept as presented; the final report adds measurements the poster
does not have (gate-level power, matrix-product cycle sweep, virtual-pin Fmax).
