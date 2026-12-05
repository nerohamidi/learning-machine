"""Summarize the testbench-list runs of zero skipping by addressing (logs_ext/ from run_zg_addr.sh: core_tb_win.v, core_tb_os_skip.v).

Energy uses exactly the conventions of software/scripts/zg_energy_model.py (imported, not copied):
  array = toggle/clock activity calibrated on the dense random OS control (os_rand), 16b-MAC units
  SRAM  = 12 per 32b xmem/wmem access, 48 per 128b pmem access (all fills and accesses the monitor counts)
  guard bit = FLAG x 12 per lookup or write (nominal 1/8, range 1/32..1/4)
Configurations
  WS  a0z0 today, zg=0 | a0z1 today, zg=1 (PE gating + word-guarded fetch) |
      a1z1 window + pad skip (W5), PE gating on, NO guard-bit file needed (all SRAM accesses counted as real) |
      a2z1 window + zero skip (W6): guard bits looked up by the address generator (+1 flag write per xmem write)
  OS  s0z0 today, zg=0 | s0z1 today, zg=1 | s1z1 step skip (O2): 2 guard lookups per step + flag writes
Usage: python3 summarize_ext.py > summary_ext.md   (repo: image 0 only; results_full/summary_ext.md has 10/5 images)
"""
import glob
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'software', 'scripts'))
import zg_energy_model as zm  # noqa: E402

FLAG0, FLAGS = zm.FLAG0, zm.FLAGS


def parse(path):
    t = open(path).read()
    d = dict(res=re.search(r'RESULT: (\w+)', t).group(1) if 'RESULT' in t else 'NONE')
    if d['res'] == 'NONE':
        return d
    a = re.search(r'MACs issued (\d+), zero-guarded (\d+).*?a_q (\d+)\s+b_q (\d+)\s+product (\d+)\s+c_q (\d+)'
                  r'.*?reg write-enable bits (\d+)', t)
    s = re.search(r'xmem rd (\d+) wr (\d+) \| wmem rd (\d+) wr (\d+) \| pmem rd (\d+) wr (\d+)', t)
    f = re.search(r'gated xmem rd (\d+) wr (\d+) \| gated wmem rd (\d+) wr (\d+)', t)
    c = re.search(r'total (\d+)', t)
    mac, g, ta, tb, tp, tc, reg = map(int, a.groups())
    xr, xw, wr, ww, pr, pw = map(int, s.groups())
    gxr, gxw, gwr, gww = map(int, f.groups())
    fl = re.search(r'guard-flag lookups (\d+)', t)
    d.update(mac=mac, guarded=g, ta=ta, tb=tb, tp=tp, tc=tc, reg=reg, n32=xr + xw + wr + ww, xw=xw + ww,
             pm=pr + pw, gated=gxr + gxw + gwr + gww, cyc=int(c.group(1)), lookups=int(fl.group(1)) if fl else 0)
    m = re.search(r'compute \([^)]*\) (\d+)', t)
    d['cyc_compute'] = int(m.group(1))
    return d


def energy(d, cfg, flag):
    arr = zm.activity_energy(d)
    sram = zm.E_SRAM32 * d['n32'] + zm.E_SRAM128 * d['pm']
    e32 = zm.E_SRAM32
    if cfg in ('a0z1', 's0z1'):                       # today's word-guarded fetch
        sram += -e32 * d['gated'] + flag * e32 * d['n32']
    elif cfg in ('a2z1', 's1z1'):                     # address generator reads the guard bits
        sram += flag * e32 * (d['lookups'] + d['xw'])
    return arr, sram


def main():
    runs = defaultdict(dict)        # (layer, variant) -> cfg -> [dicts]
    fails, muts = [], []
    for p in sorted(glob.glob(os.path.join(HERE, 'logs_ext', '*.log'))):
        name = os.path.basename(p)[:-4]
        m = re.match(r'(os_)?img(\d+)_(f\d+(?:_perm)?)_(\w+)$', name)
        flow, img, layer, cfg = ('OS' if m.group(1) else 'WS'), int(m.group(2)), m.group(3), m.group(4)
        d = parse(p)
        if cfg.startswith('mut'):
            muts.append((name, d['res']))
            continue
        if d['res'] != 'PASS':
            fails.append((name, d['res']))
            continue
        runs[(flow, layer)].setdefault(cfg, {})[img] = d
    npass = sum(len(v) for r in runs.values() for v in r.values())
    print('## Zero skipping by addressing: RTL results (unchanged hardware/verilog, new address generators)\n')
    print(f'{npass} runs PASS (bit-exact against out_otile*.txt), {len(fails)} fail'
          + (': ' + ', '.join(f'{a} {b}' for a, b in fails) if fails else '') + '. Mutation runs (must FAIL): '
          + ', '.join(f'{a} → {b}' for a, b in muts) + '.\n')
    print('Means over the images that ran (f27: 10, f24/f29: 5 CIFAR-10 test images). Energy = array (toggle model) + '
          f'SRAM, 16b-MAC units, guard bit {FLAG0:.3f} x a 32b access [range {FLAGS[0]:.3f}..{FLAGS[-1]:.3f}].\n')
    labels = {'a0z0': 'today, zg=0', 'a0z1': 'today, zg=1 (PE gating + word guard)', 'a1z1': 'window, pad skip (no flags)',
              'a2z1': 'window, zero skip', 's0z0': 'today, zg=0', 's0z1': 'today, zg=1 (PE gating + word guard)',
              's1z1': 'step skip'}
    print('| flow | layer | addressing | images | total cycles | MACs issued | xmem+wmem accesses | pmem accesses | '
          'array energy | SRAM energy | on-chip energy [guard-bit range] |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    order = [('WS', 'f27'), ('WS', 'f24'), ('WS', 'f24_perm'), ('WS', 'f29'), ('OS', 'f27'), ('OS', 'f24'), ('OS', 'f29')]
    for key in order:
        if key not in runs:
            continue
        r = runs[key]
        base = 'a0z0' if key[0] == 'WS' else 's0z0'
        if base not in r:
            continue
        imgs = sorted(set.intersection(*[set(v) for v in r.values()]))
        if not imgs:
            continue

        def mean(cfg, fn):
            return sum(fn(r[cfg][i]) for i in imgs) / len(imgs)
        b = {k: mean(base, lambda d, k=k: d[k]) for k in ('cyc', 'mac', 'n32', 'pm')}
        eb = mean(base, lambda d: sum(energy(d, base, FLAG0)))
        ab = mean(base, lambda d: energy(d, base, FLAG0)[0])
        sb = mean(base, lambda d: energy(d, base, FLAG0)[1])
        for cfg in sorted(r):
            v = {k: mean(cfg, lambda d, k=k: d[k]) for k in ('cyc', 'mac', 'n32', 'pm')}
            ea = mean(cfg, lambda d: energy(d, cfg, FLAG0)[0])
            es = mean(cfg, lambda d: energy(d, cfg, FLAG0)[1])
            rng = [mean(cfg, lambda d, f=f: sum(energy(d, cfg, f))) / mean(base, lambda d, f=f: sum(energy(d, base, f)))
                   for f in FLAGS]
            pc = lambda x, y: f'{100 * (x / y - 1):+.1f}%' if cfg != base else f'{x:,.0f}'
            lay = key[1].replace('_perm', ' (regrouped channels)')
            print(f"| {key[0]} | {lay} | {labels[cfg]} | {len(imgs)} | {pc(v['cyc'], b['cyc'])} | {pc(v['mac'], b['mac'])} | "
                  f"{pc(v['n32'], b['n32'])} | {pc(v['pm'], b['pm'])} | {pc(ea, ab)} | {pc(es, sb)} | "
                  + (f"{pc(ea + es, eb)} [{100 * (min(rng) - 1):+.1f}, {100 * (max(rng) - 1):+.1f}]" if cfg != base
                     else f'{eb:,.0f}') + ' |')
    # regrouped f24 vs plain f24, same images: interior zero-skip gain
    if ('WS', 'f24') in runs and ('WS', 'f24_perm') in runs:
        a, p = runs[('WS', 'f24')].get('a2z1', {}), runs[('WS', 'f24_perm')].get('a2z1', {})
        imgs = sorted(set(a) & set(p))
        if imgs:
            ma = sum(a[i]['mac'] for i in imgs) / len(imgs)
            mp = sum(p[i]['mac'] for i in imgs) / len(imgs)
            print(f'\nf24 window zero skip, regrouped vs original channel order (same {len(imgs)} images): '
                  f'MACs issued {100 * (mp / ma - 1):+.1f}%.')


if __name__ == '__main__':
    main()
