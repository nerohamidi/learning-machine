"""The bus-flattened post-fit netlist (quartus_eda --flatten_buses=on, needed so the power analyzer can match
every register bit in the VCD) has scalar ports such as l0_in_5. This renames the netlist module to corelet_gl
and writes a `corelet` wrapper with the RTL's bused ports, so core.v and the testbenches are unchanged.
Usage: python3 make_wrapper.py netlist/corelet.vo   (rewrites it in place, writes netlist/corelet_wrap.v)"""
import re, sys
from collections import defaultdict
p = sys.argv[1]
s = open(p).read()
s = re.sub(r'^module corelet \(', 'module corelet_gl (', s, count=1, flags=re.M)  # idempotent
open(p, 'w').write(s)
hdr = re.search(r'^module corelet_gl \((.*?)\);', s, re.S | re.M).group(1)
hdr_ports = set(re.findall(r'\w+', hdr))
dirs = [(d, n) for d, n in re.findall(r'^(input|output)\s+(\w+);', s, re.M) if n in hdr_ports]
bus, single = defaultdict(dict), []
for d, n in dirs:
    m = re.fullmatch(r'(\w+?)_(\d+)', n)
    if m and m.group(1) in ('l0_in', 'ififo_in', 'pmem_q', 'sfp_out'):
        bus[m.group(1)][int(m.group(2))] = d
    else:
        single.append((d, n))
out = ['`timescale 1 ps/1 ps', 'module corelet (']
ports = [n for _, n in single] + list(bus)
out.append(',\n'.join('  ' + n for n in ports) + ');')
for d, n in single:
    out.append(f'  {d} {n};')
for b, bits in bus.items():
    out.append(f'  {list(bits.values())[0]} [{max(bits)}:0] {b};')
conn = [f'.{n}({n})' for _, n in single] + [f'.{b}_{i}({b}[{i}])' for b, bits in bus.items() for i in sorted(bits)]
out.append('  corelet_gl corelet_instance (' + ', '.join(conn) + ');')
out.append('endmodule')
open(p.replace('corelet.vo', 'corelet_wrap.v'), 'w').write('\n'.join(out) + '\n')
print('buses:', {b: len(v) for b, v in bus.items()}, 'scalars:', len(single))
