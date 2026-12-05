"""Summarize the RTL address-generator runs (logs_rtl/ from run_zg_addr.sh) against
  - the baseline of the same images (logs_ext/: WS a0z0, OS s0z0), and
  - the ideal testbench address lists of the same images (logs_ext/: a1z1, a2z1, s1z1).
Energy: the same model as summarize_ext.py (imported). Guard-bit cost: every bit of every
W-bit group the generator reads is charged as one flag lookup (FLAG x a 32b access), plus one flag write per
xmem/wmem write; pad skip (a1) reads no flags.
Usage: python3 summarize_rtl.py > summary_rtl.md
"""
import glob
import importlib.util
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = HERE
spec = importlib.util.spec_from_file_location('summarize_ext', os.path.join(EXT, 'summarize_ext.py'))
se = importlib.util.module_from_spec(spec)
spec.loader.exec_module(se)
FLAG0 = se.FLAG0


def parse_rtl(path, w):
    d = se.parse(path)
    if d['res'] != 'PASS':
        return d
    t = open(path).read()
    m = re.search(r'rtl generator: issued (\d+) \| bubbles (\d+).*?list errors (\d+) \| guard group reads (\d+)', t)
    d['issued'], d['bubbles'], d['list_err'], d['grp'] = map(int, m.groups())
    e = re.search(r'empty passes (\d+)', t)
    d['empty'] = int(e.group(1)) if e else 0
    d['lookups'] = d['grp'] * w
    return d


def main():
    old = defaultdict(dict)                 # (flow, layer, cfg) -> img -> d
    for p in glob.glob(os.path.join(EXT, 'logs_ext', '*.log')):
        m = re.match(r'(os_)?img(\d+)_(f\d+(?:_perm)?)_(\w+)$', os.path.basename(p)[:-4])
        if not m or m.group(4).startswith('mut'):
            continue
        d = se.parse(p)
        if d['res'] == 'PASS':
            old[('OS' if m.group(1) else 'WS', m.group(3), m.group(4))][int(m.group(2))] = d
    new = defaultdict(dict)                 # (flow, layer, cfg, W) -> img -> d
    fails, muts, n_pass, rand = [], [], 0, []
    for p in sorted(glob.glob(os.path.join(HERE, 'logs_rtl', '*.log'))):
        name = os.path.basename(p)[:-4]
        if name.startswith('rand_'):
            d = se.parse(p)
            t = open(p).read()
            em = re.search(r'empty passes (\d+)', t)
            rand.append((name, d['res'], int(em.group(1)) if em else 0))
            continue
        m = re.match(r'(os_)?img(\d+)_(f\d+(?:_perm)?)_(\w+)_w(\d+)$', name)
        flow, img, layer, cfg, w = ('OS' if m.group(1) else 'WS'), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))
        d = parse_rtl(p, w)
        if cfg.startswith('mut'):
            muts.append((name, d['res']))
            continue
        if d['res'] != 'PASS':
            fails.append((name, d['res']))
            continue
        n_pass += 1
        new[(flow, layer, cfg, w)][img] = d
    print('## Zero skipping by addressing: RTL address generator (rtl/zg_addr_gen.v) driving the unchanged core\n')
    print(f'{n_pass} runs PASS (bit-exact outputs, issue stream identical to the testbench reference list in every pass, '
          f'every guard-group read equal to core.v\'s xz/wz), {len(fails)} fail'
          + (': ' + ', '.join(f'{a} {b}' for a, b in fails) if fails else '') + '. Mutation runs (must FAIL): '
          + ', '.join(f'{a} → {b}' for a, b in muts) + '.\n')
    rp = [r for r in rand if r[1] == 'PASS']
    print(f'Random-data stress (stim_rand/, W = 8): {len(rp)}/{len(rand)} runs PASS'
          + ('' if len(rp) == len(rand) else ' (FAIL: ' + ', '.join(r[0] for r in rand if r[1] != 'PASS') + ')')
          + f'; WS passes with nothing to issue (skipped, prefetch only): {sum(r[2] for r in rand)}.\n')
    print('Changes vs today with zg = 0 (same images; f27: 10, f24/f29: 5). "ideal" = the testbench address list of '
          'core_tb_win.v / core_tb_os_skip.v (no bubbles, no priming); "RTL" = this generator. WS: the generator prescans the next pass into '
          'the issue list while the current pass runs, so its bubbles are hidden; the only exposed cost is the first prescan '
          'of a layer (about 15 cycles). OS: issues go straight to the SRAMs, so bubbles cost cycles. Energy as in summary_ext.md, guard bit '
          f'{FLAG0:.3f} x a 32b access per flag bit read.\n')
    print('| flow | layer | scheme | W | total cycles: ideal | RTL | RTL vs ideal | generator cycles without an issue, per run (WS: hidden) | '
          'on-chip energy: ideal | RTL |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    order = [('WS', 'f27'), ('WS', 'f24'), ('WS', 'f24_perm'), ('WS', 'f29'), ('OS', 'f27'), ('OS', 'f24'), ('OS', 'f29')]
    names = {'a1': ('window, pad skip', 'a1z1'), 'a2': ('window, zero skip', 'a2z1'), 's1': ('step skip', 's1z1')}
    for flow, layer in order:
        base = old.get((flow, layer, 'a0z0' if flow == 'WS' else 's0z0'))
        if not base:
            continue
        for cfg in (['a1', 'a2'] if flow == 'WS' else ['s1']):
            label, ocfg = names[cfg]
            ideal = old.get((flow, layer, ocfg), {})
            for w in (4, 8, 16):
                rt = new.get((flow, layer, cfg, w))
                if not rt:
                    continue
                imgs = sorted(set(rt) & set(base) & set(ideal))
                if not imgs:
                    continue
                mean = lambda D, f: sum(f(D[i]) for i in imgs) / len(imgs)
                cb, ci, cr = (mean(D, lambda d: d['cyc']) for D in (base, ideal, rt))
                eb = mean(base, lambda d: sum(se.energy(d, base_cfg(flow), FLAG0)))
                ei = mean(ideal, lambda d: sum(se.energy(d, ocfg, FLAG0)))
                er = mean(rt, lambda d: sum(se.energy(d, ocfg, FLAG0)))
                units = mean(rt, lambda d: d['bubbles'])
                pc = lambda x, y: f'{100 * (x / y - 1):+.1f}%'
                print(f'| {flow} | {layer.replace("_perm", " (regrouped)")} | {label} | {w} | {pc(ci, cb)} | {pc(cr, cb)} | '
                      f'{pc(cr, ci)} | {units:,.0f} | {pc(ei, eb)} | {pc(er, eb)} |')


def base_cfg(flow):
    return 'a0z0' if flow == 'WS' else 's0z0'


if __name__ == '__main__':
    main()
