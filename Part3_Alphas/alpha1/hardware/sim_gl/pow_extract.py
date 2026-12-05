"""Pull the small tables out of a Quartus power report (.pow.rpt): the power-by-hierarchy table (top levels
only) and the confidence metric details (how many signals got their activity from the simulation VCD).
Usage: python3 pow_extract.py corelet.pow.rpt > pow_hier.txt"""
import sys

want = ('; Power Analyzer Summary', '; Thermal Power Dissipation by Hierarchy', '; Confidence Metric Details',
        '; Thermal Power Dissipation by Block Type ')
out, keep, depth_rows = [], False, 0
with open(sys.argv[1], errors='replace') as f:
    for line in f:
        if line.startswith(';') and any(line.startswith(w) for w in want):
            keep, depth_rows = True, 0
            title = line
            out.append('\n' + line.rstrip())
            continue
        if keep:
            if not line.strip():
                keep = False
                continue
            if 'Hierarchy' in title:
                # keep the corelet row and its direct children only (indent <= 5)
                name = line.split(';')[1] if line.count(';') > 2 else ''
                lead = len(name) - len(name.lstrip(' '))
                if line.startswith("+") or lead <= 5 or 'Compilation Hierarchy' in line:
                    out.append(line.rstrip()[:200])
            else:
                out.append(line.rstrip()[:200])
print('\n'.join(out))
