"""Copy only the cell models the post-fit netlist uses (and what they instantiate) out of Quartus's
cycloneiv_atoms.v; iverilog cannot parse some unused models in that file (PLL).
Usage: python3 extract_cells.py netlist/cycloneiv_atoms.v netlist/corelet.vo > netlist/cycloneiv_cells.v"""
import re, sys
lib = open(sys.argv[1], errors='replace').read()
blocks = {}
for m in re.finditer(r'^(module|primitive)\s+(\w+)(.*?)^(endmodule|endprimitive)', lib, re.S | re.M):
    blocks[m.group(2)] = m.group(0)
used = set(re.findall(r'^\s*(cycloneiv_\w+)\s', open(sys.argv[2]).read(), re.M))
need, todo = [], sorted(used)
while todo:
    n = todo.pop()
    if n in need or n not in blocks:
        continue
    need.append(n)
    for other in blocks:
        if other != n and re.search(r'^\s*' + other + r'\b', blocks[n], re.M):
            todo.append(other)
pre = lib[:lib.find('module ') if 'primitive' not in lib[:lib.find('module ')] else lib.find('primitive ')]
print('`timescale 1 ps/1 ps')
for n in reversed(need):
    print(blocks[n] + '\n')
sys.stderr.write('extracted: ' + ' '.join(sorted(need)) + '\n')
