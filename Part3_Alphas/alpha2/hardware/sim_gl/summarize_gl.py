"""Summarize the gate-level runs (run_gl_power.sh): verification result of the post-fit netlist and the
simulation-driven Quartus power, turned into energy per workload.

Energy of a workload = core dynamic power (Quartus, with the VCD's real toggle rates at 50 MHz) x window length.
The window is the testbench's monitor window (mon_en): the same span the RTL cycle counts and SRAM counts cover.
Static power (~120 mW) and I/O power are listed but not charged: static power is a property of the (mostly empty)
150k-LE device, and the I/O pins exist only because the corelet is the FPGA's top level.

Usage (from Part3_Alphas/alpha2/hardware/sim_gl): python3 summarize_gl.py > reports/summary.md   (also writes reports/energy.csv)
"""
import csv
import glob
import os
import re

BLOCKS = [('mac_array', 'mac_array:mac_array_instance'), ('L0', 'l0:l0_instance'), ('IFIFO', 'l0:ififo_instance'),
          ('OFIFO', 'ofifo:ofifo_instance'), ('SFU', 'sfu:sfu_instance')]


def num(s, key):
    m = re.search(key + r'\s*:\s*([\d.]+) mW', s)
    return float(m.group(1)) if m else float('nan')


def hier(txt):
    """dynamic power (block + routing) per child of corelet, and the corelet's own level (clock tree etc.)"""
    out = {}
    for line in txt.splitlines():
        if not line.startswith(';') or '|' not in line:
            continue
        f = [x.strip() for x in line.split(';')]
        if len(f) < 6:
            continue
        name = f[1]
        def dyn(col, own=False):
            m = re.match(r'([\d.]+) mW \(([\d.]+) mW\)', col)
            return float(m.group(2 if own else 1)) if m else 0.0
        if name == '|corelet':
            out['corelet (top level: clock tree, glue)'] = dyn(f[3], True) + dyn(f[5], True)
            out['_total'] = dyn(f[3]) + dyn(f[5])
        for short, full in BLOCKS:
            if name == '|' + full:
                out[short] = dyn(f[3]) + dyn(f[5])
    return out


rows = []
for d in sorted(glob.glob('reports/*/')):
    n = os.path.basename(d.rstrip('/'))
    if not os.path.exists(d + 'corelet.pow.summary'):
        continue
    s = open(d + 'corelet.pow.summary').read()
    log = open(f'logs/{n}.log').read()
    ev = re.findall(r'GL_WINDOW (start|end) +(\d+) ps', log)   # first start .. last end (as vcd_window.py)
    t_ns = (max(int(t) for k, t in ev if k == 'end') - min(int(t) for k, t in ev if k == 'start')) / 1000
    h = hier(open(d + 'pow_hier.txt').read())
    conf = re.search(r'Power Estimation Confidence\s*:\s*(\w+)', s).group(1)
    r = dict(name=n, result='PASS' if 'RESULT: PASS' in log else 'FAIL', cycles=round(t_ns / 20),
             core_dyn_mW=num(s, 'Core Dynamic Thermal Power Dissipation'),
             static_mW=num(s, 'Core Static Thermal Power Dissipation'), io_mW=num(s, 'I/O Thermal Power Dissipation'),
             confidence=conf)
    r['core_dyn_nJ'] = r['core_dyn_mW'] * t_ns / 1000
    for k, v in h.items():
        if not k.startswith('_'):
            r[k + '_nJ'] = v * t_ns / 1000
    rows.append(r)

keys = ['name', 'result', 'cycles', 'core_dyn_mW', 'core_dyn_nJ'] + [b + '_nJ' for b, _ in BLOCKS] + \
       ['corelet (top level: clock tree, glue)_nJ', 'static_mW', 'io_mW', 'confidence']
with open('reports/energy.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    wr.writeheader()
    wr.writerows(rows)

print('## Post-fit netlist: verification and simulation-driven power (50 MHz, slow 100 °C models)\n')
print('| workload | outputs | window cycles | core dynamic (mW) | energy (nJ) | array | L0 | IFIFO | OFIFO | SFU | '
      'clock+glue | confidence |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    g = lambda k: f"{r.get(k + '_nJ', 0):.1f}"
    print(f"| {r['name']} | {r['result']} | {r['cycles']:,} | {r['core_dyn_mW']:.1f} | {r['core_dyn_nJ']:.1f} | "
          f"{g('mac_array')} | {g('L0')} | {g('IFIFO')} | {g('OFIFO')} | {g('SFU')} | "
          f"{g('corelet (top level: clock tree, glue)')} | {r['confidence']} |")
p1 = 'logs/p1.log'
if os.path.exists(p1):
    print('\nPart 1 template testbench on the post-fit netlist:',
          'PASS' if 'No error detected' in open(p1).read() else 'FAIL')
