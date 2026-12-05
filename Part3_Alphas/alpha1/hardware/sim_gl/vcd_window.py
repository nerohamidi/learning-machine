"""Cut a gate-level VCD down to the measured window and make the corelet the top scope, so the Quartus
power analyzer can read it without extra settings.

  - drops the testbench and wrapper scopes above the post-fit netlist (its top entity is corelet)
  - keeps only [start, end) ps (the GL_WINDOW lines printed by the testbench, i.e. the monitor window),
    writes the state at `start` as the initial $dumpvars and shifts time so the window starts at 0

Usage: python3 vcd_window.py in.vcd out.vcd <log with GL_WINDOW lines>
"""
import re
import sys

src, dst, log = sys.argv[1:4]
# testbenches with several monitor windows (one per attention head): span the first start to the last end
ev = re.findall(r'GL_WINDOW (start|end) +(\d+) ps', open(log).read())
t0 = min(int(t) for k, t in ev if k == 'start')
t1 = max(int(t) for k, t in ev if k == 'end')
assert t1 > t0 and ev[-1][0] == 'end', 'incomplete window in ' + log

fi = open(src)
fo = open(dst, 'w')
depth = 0
keep_from = None
n_cl = 0
header = []
for line in fi:
    s = line.strip()
    if s.startswith('$scope'):
        depth += 1
        if s.split()[2] == 'corelet_instance':
            n_cl += 1                      # the 2nd one is the netlist inside the bus wrapper (make_wrapper.py)
            if keep_from is None and n_cl == 2:
                keep_from = depth
        if keep_from is not None and depth >= keep_from:
            header.append(line)
        continue
    if s.startswith('$upscope'):
        if keep_from is not None and depth >= keep_from:
            header.append(line)
        depth -= 1
        continue
    if s.startswith('$var'):
        if keep_from is not None and depth >= keep_from:
            header.append(line)
        continue
    if s.startswith('$enddefinitions'):
        break
    if s.startswith('$timescale') or s.startswith('$date') or s.startswith('$version'):
        header.append(line)
        if '$end' not in s:
            for l2 in fi:
                header.append(l2)
                if '$end' in l2:
                    break
fo.writelines(header)
fo.write('$enddefinitions $end\n')

# timescale of the source (iverilog writes "1ps")
state = {}
t = 0
started = False
buf = []
for line in fi:
    c = line[0]
    if c == '#':
        t = int(line[1:])
        if not started and t >= t0:
            fo.write('#0\n$dumpvars\n')
            for k, v in state.items():
                fo.write(f'{v}{k}\n' if len(v) == 1 else f'b{v} {k}\n')
            fo.write('$end\n')
            started = True
        if t >= t1:
            fo.write(f'#{t1 - t0}\n')
            break
        if started and t > t0:
            fo.write(f'#{t - t0}\n')
        continue
    if c in '01xzXZ':
        if started:
            fo.write(line)
        else:
            state[line[1:].strip()] = c
    elif c in 'bB':
        if started:
            fo.write(line)
        else:
            v, k = line[1:].split()
            state[k] = v
    # $dumpvars / $end / comments before the window are folded into `state`
fo.close()
print(f'{dst}: window {t0}..{t1} ps ({(t1 - t0) / 20000:.0f} cycles at 50 MHz)')
