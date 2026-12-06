"""Report v3 waveform figures: real GTKWave screenshots, reusing the capture code of make_gtkwave_figs.py.

    cd Part4_docs/report && conda run -n ml python scripts/make_v3_gtkwave_figs.py [name ...]

Needs: python-xlib + Pillow (env ml), xdotool, an X display (WSLg :0), GTKWave (hdl env). GTKWave windows open briefly.
Inputs:  waves/vcd/*.vcd  (how each was made: waves/README.md; *.vcd is git-ignored, keep the local copies)
Outputs: figs/gtk3_<name>.png (cropped), and waves/gtkw/<name>/ with the exact GTKWave view kept for later:
         .gtkwaverc, fig.gtkw (opens the same view: `cd waves/gtkw/<name> && gtkwave fig.gtkw`), fig.tcl (zoom +
         markers), raw.png (uncropped window grab).
Cycle windows below come from the VCDs themselves (1 clock = 1000 ps); see the event list printed by --events.
"""
import os
import subprocess
import sys

import make_gtkwave_figs as g
from Xlib import display

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
VCD = os.path.join(REPORT, 'waves', 'vcd')
KEEP = os.path.join(REPORT, 'waves', 'gtkw')


def rc(sig_pt, wave_pt):
    return g.RC.replace('fontname_signals Sans 20', f'fontname_signals Sans {sig_pt}') \
               .replace('fontname_waves Sans 15', f'fontname_waves Sans {wave_pt}')


def export(name, vcd, top, signals, c0, c1, markers, win_w, sig_pt, wave_pt, names_w):
    work = os.path.join(KEEP, name)
    os.makedirs(work, exist_ok=True)
    g.WIN_W = win_w
    gtkw = g.gtkw_file(top, signals).replace('[signals_width] 150', f'[signals_width] {names_w}')
    gtkw = f'[dumpfile] "{os.path.abspath(vcd)}"\n' + gtkw
    for fn, text in [('.gtkwaverc', rc(sig_pt, wave_pt)), ('fig.gtkw', gtkw), ('fig.tcl', g.tcl_file(c0, c1, markers))]:
        with open(os.path.join(work, fn), 'w') as f:
            f.write(text)
    proc = subprocess.Popen([g.gtkwave_bin(), '-S', 'fig.tcl', os.path.abspath(vcd), 'fig.gtkw'], cwd=work,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        im = g.capture(display.Display(), g.wait_for_window(proc.pid))
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    im.save(os.path.join(work, 'raw.png'))
    out = g.crop(im)
    out.save(os.path.join(g.FIGS, f'gtk3_{name}.png'))
    print(f'gtk3_{name}.png: cycles {c0}-{c1}, {len(signals)} signals, {out.size[0]} x {out.size[1]} px')


COL = dict(win_w=1000, sig_pt=22, wave_pt=16, names_w=175)     # one IEEE column (3.5 in)
WIDE = dict(win_w=1500, sig_pt=20, wave_pt=12, names_w=165)    # full text width (7.2 in)

P1 = [('l0_wr_q', 'L0 write', False), ('load_q', 'kernel load', False), ('execute_q', 'execute', False),
      ('ofifo_rd_q', 'OFIFO read', False), ('WEN_pmem_q', 'pmem write', True)]
FIGS = {
    # Part 1, features[27], tiled testbench: template (+fast=0) vs optimized (+fast=1) schedule, same 204-cycle window.
    # Template kij pass = reset to reset, cycles 50-251 (201 cycles); optimized passes repeat every 94 cycles.
    'p1_template': (dict(vcd='part1_f27_fast0.vcd', top='core_tb_tiled', signals=P1, c0=48, c1=252, markers=[]), COL),
    'p1_optimized': (dict(vcd='part1_f27_fast1.vcd', top='core_tb_tiled', signals=P1, c0=57, c1=261, markers=[]), COL),
    # Part 2, differential mode, kij 0: weights loaded once (load at 1731), then 5 passes of 324 cycles from 1758.
    # act_signed rises at 2406 = start of dX1 (frames are unsigned, so X0 hi/lo run unsigned).
    'p2_kij0': (dict(vcd='part2_diff.vcd', top='core_tb_p2',
                     signals=[('load_q', 'weight load', False), ('execute_q', 'execute', False),
                              ('act_signed_q', 'act_signed', False), ('shift4_q', 'shift4', False),
                              ('add_q_q', 'accumulate', False), ('WEN_pmem_q', 'pmem write', True)],
                     c0=1700, c1=3460,
                     markers=[(1758 + 324 * p, lab) for p, lab in enumerate(['X0 hi', 'X0 lo', 'dX1', 'dX2', 'dX3'])]),
                WIDE),
    # Alpha 3, one attention head (layer 0, head 0): A = OS phase (os 209-304, weights via IFIFO, drain 294-302),
    # R = requantize (rq 306-324), B = WS phase (two kernel loads of S, queries streamed, divide by normalizer).
    'attn_head': (dict(vcd='alpha3_attn_l0.vcd', top='core_tb_attn',
                       signals=[('os_q', 'OS mode', False), ('ififo_rd_q', 'IFIFO read', False),
                                ('execute_q', 'execute', False), ('drain_q', 'drain', False),
                                ('rq_q', 'requantize', False), ('load_q', 'kernel load', False),
                                ('norm_q', 'divide', False)],
                       c0=185, c1=580, markers=[(209, 'A'), (305, 'R'), (325, 'B')]), COL),
    # Alpha 2, features[27] image 0, RTL address generator (W = 8): no skipping (+addr=0) vs zero skip (+addr=2).
    # Whole layer, same 0-900 window: 9 passes end at 886 vs 670.
    'zs_off': (dict(vcd='alpha2_f27_addr0.vcd', top='core_tb_win_rtl',
                    signals=[('load_q', 'kernel load', False), ('execute_q', 'execute', False)],
                    c0=40, c1=900, markers=[]), COL),
    'zs_on': (dict(vcd='alpha2_f27_addr2.vcd', top='core_tb_win_rtl',
                   signals=[('load_q', 'kernel load', False), ('execute_q', 'execute', False)],
                   c0=40, c1=900, markers=[]), COL),
}

if __name__ == '__main__':
    for name in (sys.argv[1:] or FIGS):
        spec, size = FIGS[name]
        spec = dict(spec, vcd=os.path.join(VCD, spec['vcd']))
        export(name, **spec, **size)
