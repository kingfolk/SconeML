"""Black-box acceptance and mutation checks for the compiled Lean checker."""
from pathlib import Path
import subprocess

binary = Path(__file__).resolve().parent / '.lake/build/bin/sconeml-proof'


def check(plan, accept=True):
    run = subprocess.run([binary, *plan.split()], text=True, capture_output=True, timeout=10)
    assert run.returncode in ((0,) if accept else (2, 3)), (plan, run)
    assert run.stdout == ('scone1 accepted\n' if accept else ''), run


# CPU multiply and bias, GPU adjacent-pair reduction, two alternating slots.
plan = """scone1 3 7 5 1
0:7:0:0:0:1:0:0:0:3:3:0:3
1:0:5:0:1:2:1:1:0:3:3:0:3
3:0:0:1:2:1:2:2:1:3:2:0:1
3:0:0:1:1:2:3:3:0:2:1:0:1"""
check(plan)
rows = plan.splitlines()
for index, row in enumerate(rows[1:], 1):
    fields = row.split(':')
    for position, old in enumerate(fields):
        # Destination slots can be chosen freely if disjoint and live.
        if position == 5 and index == 4:
            continue
        changed = fields.copy()
        changed[position] = str(int(old) + 1)
        bad = rows.copy()
        bad[index] = ':'.join(changed)
        check('\n'.join(bad), False)
check('\n'.join(rows[:-1]), False)
check(plan.replace('2:1:2:2:1', '2:2:2:2:1'), False)
check(plan.replace('7 5 1', '7 6 1'), False)
check('scone1 3 7 5 1', False)
check('scone1 0 0 0 0 2:0:0:1:0:1:0:0:1:0:0:0:0')
check('scone1 4294967295 0 0 0 2:0:0:1:0:1:0:0:1:4294967295:4294967295:0:134217728', False)
check('scone1 4294967295 0 0 0 2:0:0:0:0:1:0:0:0:4294967295:4294967295:0:4294967295')
print('Lean plan semantics, dependencies, mutations and u32 boundary passed')
