"""+alpha C: turn the zero-guard toggle counts into a (modelled) energy estimate.

Input: the activity/SRAM lines that hardware/sim/toggle_mon.vh prints in hardware/sim/alpha_logs/*_zg{0,1}.log.
Run from Part3_Alphas/alpha1/software/ (any python3):  python scripts/zg_energy_model.py > ../hardware/sim/alpha_logs/zg_energy_model.md

Model (all assumptions are explicit and swept):
  array activity  A = toggles(a_q) + toggles(b_q) + toggles(c_q) + GAMMA * toggles(product) + BETA * reg write-enable bits
    GAMMA: internal node toggles of the 4x4 array multiplier per toggle of its 8-bit product output (nominal 4, swept 2..8)
    BETA : energy of a flop clock event without a data change, relative to a data-bit toggle (nominal 0.5, swept 0.25..1)
  calibration: on the dense random OS control (no zeros), one ungated MAC's array energy = 1/16 of a 16-bit MAC
    (4-bit MAC = 1/16 of a 16-bit MAC: slides Ch5 p14 S^2 rule, as in the report's dataflow model)
  SRAM: Eyeriss-normalized buffer access = 6 x a 16-bit MAC per 16 bits (xmem/wmem 32b word = 12, pmem 128b word = 48),
    the same costs as dataflow_model.py. SRAM counts are identical with gating on and off. DRAM is excluded (also unchanged).
  guard overhead (vs. an array with no gating hardware): the guard flops za_q (+ zb_q in OS) are clocked once per MAC
    and, as an upper bound, assumed to toggle every time: ng * MACs * (BETA + 1) activity units.
The monitor compares the same RTL with gating on and off, so the guard flops' own activity is in neither count;
'with guard' adds the bound above to the gated run.
"""
import itertools
import os
import re

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hardware', 'sim', 'alpha_logs')
BETA0, GAMMA0 = 0.5, 4
BETAS, GAMMAS = (0.25, 0.5, 1.0), (2, 4, 8)
E_SRAM32, E_SRAM128 = 12.0, 48.0           # 16-bit-MAC units, as in dataflow_model.py
CAL = 'os_rand'                            # dense random control: no zeros

# (label, log prefix, dataflow, guard flops per PE that are clocked per MAC)
RUNS = [('VGG f27', 'ws_f27_fast', 'WS', 1), ('VGG f24', 'ws_f24_fast', 'WS', 1), ('VGG f29', 'ws_f29_fast', 'WS', 1),
        ('VGG f27', 'os_f27', 'OS', 2), ('VGG f24', 'os_f24', 'OS', 2), ('VGG f29', 'os_f29', 'OS', 2),
        ('Part 2 delta frames', 'p2_diff', 'WS', 1), ('ViT attention, layer 0', 'attn_l0', 'OS+WS', 2),
        ('Dense random (control)', 'os_rand', 'OS', 2)]


def read(prefix, zg):
    t = open(os.path.join(LOGS, f'{prefix}_zg{zg}.log')).read()
    a = re.search(r'MACs issued (\d+), zero-guarded (\d+).*?a_q (\d+)\s+b_q (\d+)\s+product (\d+)\s+c_q (\d+)'
                  r'.*?reg write-enable bits (\d+)', t)
    s = re.search(r'xmem rd (\d+) wr (\d+) \| wmem rd (\d+) wr (\d+) \| pmem rd (\d+) wr (\d+)', t)
    mac, g, ta, tb, tp, tc, reg = map(int, a.groups())
    xr, xw, wr, ww, pr, pw = map(int, s.groups())
    f = re.search(r'gated xmem rd (\d+) wr (\d+) \| gated wmem rd (\d+) wr (\d+) \| zero fields in reads '
                  r'\(16b/8b/4b\): xmem (\d+) (\d+) (\d+)  wmem (\d+) (\d+) (\d+)', t)
    gxr, gxw, gwr, gww, xh, xb, xn, wh, wb, wn = map(int, f.groups()) if f else (0,) * 10
    return dict(mac=mac, guarded=g, ta=ta, tb=tb, tp=tp, tc=tc, reg=reg,
                sram=E_SRAM32 * (xr + xw + wr + ww) + E_SRAM128 * (pr + pw),
                n32=xr + xw + wr + ww, n32_rd=xr + wr, n32_wr=xw + ww, g_rd=gxr + gwr, g_wr=gxw + gww,
                zh=xh + wh, zb=xb + wb, zn=xn + wn, pmem=E_SRAM128 * (pr + pw))


def activity(d, beta, gamma):
    return d['ta'] + d['tb'] + d['tc'] + gamma * d['tp'] + beta * d['reg']


def evaluate(prefix, ng, beta, gamma):
    """percent changes, gating on vs off: array, array incl. guard bound, on-chip (array + SRAM); and array share."""
    cal = read(CAL, 0)
    u = (cal['mac'] / 16) / activity(cal, beta, gamma)          # 16-bit-MAC units per activity unit
    z0, z1 = read(prefix, 0), read(prefix, 1)
    e0, e1 = u * activity(z0, beta, gamma), u * activity(z1, beta, gamma)
    ovh = u * z1['mac'] * ng * (beta + 1)
    return dict(arr=100 * (e1 - e0) / e0, arr_g=100 * (e1 + ovh - e0) / e0,
                chip=100 * (e1 - e0) / (e0 + z0['sram']), chip_g=100 * (e1 + ovh - e0) / (e0 + z0['sram']),
                share=100 * e0 / (e0 + z0['sram']), zero=100 * z1['guarded'] / z1['mac'])


def results():
    out = []
    for lab, prefix, flow, ng in RUNS:
        nom = evaluate(prefix, ng, BETA0, GAMMA0)
        sw = [evaluate(prefix, ng, b, g) for b, g in itertools.product(BETAS, GAMMAS)]
        rng = {k: (min(s[k] for s in sw), max(s[k] for s in sw)) for k in ('arr', 'arr_g', 'chip', 'share')}
        out.append(dict(label=lab, flow=flow, nom=nom, rng=rng))
    return out


if __name__ == '__main__':
    print('## Zero-guard gating: modelled energy (from toggle_mon counts)\n')
    print(f'Nominal BETA = {BETA0} (flop clock event / data toggle), GAMMA = {GAMMA0} (multiplier node toggles per product '
          f'toggle); ranges sweep BETA in {BETAS}, GAMMA in {GAMMAS}. Calibrated so an ungated MAC of the dense random '
          'OS control costs 1/16 of a 16-bit MAC; SRAM at Eyeriss costs (6x a 16-bit MAC per 16 bits); DRAM excluded. '
          '"with guard" adds an upper bound for the guard flops (clocked and toggling once per MAC).\n')
    print('| workload | flow | zero MACs | array energy, nominal [range] | with guard, nominal [range] | '
          'on-chip energy (array+SRAM), nominal [range] | array share of on-chip energy |')
    print('|---|---|---|---|---|---|---|')
    for r in results():
        n, g = r['nom'], r['rng']
        print(f"| {r['label']} | {r['flow']} | {n['zero']:.1f}% | {n['arr']:+.0f}% [{g['arr'][0]:+.0f}, {g['arr'][1]:+.0f}] | "
              f"{n['arr_g']:+.0f}% [{g['arr_g'][0]:+.0f}, {g['arr_g'][1]:+.0f}] | "
              f"{n['chip']:+.1f}% [{g['chip'][0]:+.1f}, {g['chip'][1]:+.1f}] | {n['share']:.0f}% "
              f"[{g['share'][0]:.0f}, {g['share'][1]:.0f}] |")


# ---------------------------------------------------------------------------------------------------------------
# Guarded SRAM fetch (core.v, course Ch10 p3): a guard bit per xmem/wmem word; zg = 1 gates the SRAM enable for
# all-zero words (reads and writes). Overhead: every xmem/wmem access also reads or writes its 1-bit guard,
# costed as FLAG x a 32b word access (nominal 1/8: a 1b-wide array is not 32x cheaper, its periphery dominates;
# swept 1/32 .. 1/4). Finer banks ('what if'): the 32b word split into k banks of 32/k bits, each with its own guard,
# reads gate per bank (energy per bank = word / k, Eyeriss per-16b cost); writes stay word-granular.
FLAG0, FLAGS = 1 / 8, (1 / 32, 1 / 8, 1 / 4)


def fetch_eval(prefix, flag):
    z0, z1 = read(prefix, 0), read(prefix, 1)
    base = z0['sram']                                      # SRAM energy, no guard
    word = z1['sram'] - E_SRAM32 * (z1['g_rd'] + z1['g_wr']) + flag * E_SRAM32 * z1['n32']
    zf = {2: z0['zh'], 4: z0['zb'], 8: z0['zn']}            # zero fields among reads (from the ungated run)
    bank = {k: base - E_SRAM32 / k * zf[k] - E_SRAM32 * z1['g_wr'] + k * flag * E_SRAM32 * z1['n32'] for k in zf}
    arr0 = activity_energy(z0)
    arr1 = activity_energy(z1)
    return dict(rd_gated=100 * z1['g_rd'] / max(z1['n32_rd'], 1), wr_gated=100 * z1['g_wr'] / max(z1['n32_wr'], 1),
                xw_share=100 * (base - z0['pmem']) / base,
                sram=100 * (word - base) / base, sram_b2=100 * (bank[2] - base) / base,
                sram_b8=100 * (bank[8] - base) / base,
                chip_pe=100 * (arr1 - arr0) / (arr0 + base),
                chip_fetch=100 * (word - base) / (arr0 + base),
                chip_both=100 * (arr1 + word - arr0 - base) / (arr0 + base))


def activity_energy(d, beta=BETA0, gamma=GAMMA0):
    cal = read(CAL, 0)
    return (cal['mac'] / 16) / activity(cal, beta, gamma) * activity(d, beta, gamma)


def fetch_table():
    print('\n## Guarded SRAM fetch (guard bit per 32b xmem/wmem word, checked before the access)\n')
    print(f'Guard-bit access costed at {FLAG0:.3f} of a 32b word access (range {FLAGS[0]:.3f}..{FLAGS[-1]:.3f}). '
          'pmem (128b psums) is not guarded. "2x16b / 8x4b banks" = what narrower guarded banks would give on reads '
          '(estimate from the zero-field counts; not built). On-chip = array + SRAM; PE gating from the table above.\n')
    print('| workload | flow | xmem+wmem reads gated | writes gated | xmem+wmem share of SRAM energy | SRAM energy: word guard '
          '[flag range] | 2x16b banks | 8x4b banks | on-chip: PE gating only | fetch guard only | both |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for lab, prefix, flow, ng in RUNS:
        n = fetch_eval(prefix, FLAG0)
        lo, hi = sorted(fetch_eval(prefix, f)['sram'] for f in FLAGS)[::2]
        print(f"| {lab} | {flow} | {n['rd_gated']:.1f}% | {n['wr_gated']:.1f}% | {n['xw_share']:.0f}% | "
              f"{n['sram']:+.1f}% [{lo:+.1f}, {hi:+.1f}] | {n['sram_b2']:+.1f}% | {n['sram_b8']:+.1f}% | "
              f"{n['chip_pe']:+.1f}% | {n['chip_fetch']:+.1f}% | {n['chip_both']:+.1f}% |")


if __name__ == '__main__':
    fetch_table()
