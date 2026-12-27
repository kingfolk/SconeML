"""Replay and mutate source graphs, execution plans and emitted instructions."""
from pathlib import Path
import subprocess

binary = Path(__file__).resolve().parent / '.lake/build/bin/sconeml-proof'


def check(args, accept=True):
    run = subprocess.run([binary, *args], text=True, capture_output=True, timeout=10)
    assert run.returncode in ((0,) if accept else (2, 3)), (args, run)
    assert run.stdout == (f'{args[0]} accepted\n' if accept else ''), run


def mutate(args, index, old, new):
    changed = args.copy()
    assert old in args[index]
    changed[index] = args[index].replace(old, new, 1)
    check(changed, False)


i = '(global_id 0)'
load = f'(load x {i})'


def kernel(n, limit, body):
    return f"""(kernel stage (group 32 1 1)
(input x i32)
(output y i32)
(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
(requires (le (u32 {n}) (length x)))
(requires (le (u32 {limit}) (length y)))
(if (lt {i} (u32 {limit})) (then
(store y (add {i} (u32 0)) {body})
))
)"""


def pair(n):
    def at(j):
        return f'(select (lt {j} (u32 {n})) (load x {j}) (i32 0))'
    left = f'(mul {i} (u32 2))'
    right = f'(add {left} (u32 1))'
    return kernel(n, (n+1)//2, f'(add {at(left)} {at(right)})')


# CPU multiply and bias, GPU adjacent-pair reduction, two alternating slots.
graph = '3,5,0:0,1:7,4:0:1,1:5,2:2:3,6:4'
header = ['scone2', graph, '3', '7', '5', '1']
rows = ['0:7:0:0:0:1:0:0:0:3:3:0:3', '1:0:5:0:1:2:1:1:0:3:3:0:3',
        '3:0:0:1:2:1:2:2:1:3:2:0:1', '3:0:0:1:1:2:3:3:0:2:1:0:1']
code = [f'host 3 0 (mul {load} (i32 7))', f'host 3 0 (add {load} (i32 5))', pair(3), pair(2)]
plan = header + rows + code
check(plan)
# Allow a different topological order and preserve the original operand IDs.
check(['scone2', '3,5,1:5,1:7,0:0,4:2:1,2:3:0,6:4'] + plan[2:])
for index, row in enumerate(rows):
    fields = row.split(':')
    for position, old in enumerate(fields):
        if position == 5 and index == 3:  # a fresh last destination is legal
            continue
        changed = fields.copy()
        changed[position] = str(int(old) + 1)
        mutate(plan, len(header)+index, row, ':'.join(changed))
check(header + rows[:-1] + code[:-1], False)
check(header + rows, False)
check(plan[:-1], False)
check(['scone1'] + plan[2:], False)
check(header, False)
mutate(plan, 3, '7', '6')
for old, new in [('3,5,', '4,5,'), ('3,5,', '3,4,'), ('0:0', '0:1'), ('1:7', '1:6'),
                 ('4:0:1', '4:0:3'), ('4:0:1', '4:1:0'), ('2:2:3', '2:2:1'),
                 ('2:2:3', '4:2:3'), ('6:4', '6:2'), ('6:4', '6:99')]:
    mutate(plan, 1, old, new)
for index, old, new in [(-4, 'host 3', 'host 2'), (-4, 'i32 7', 'i32 8'),
                        (-3, 'add', 'mul'), (-2, '32 1 1', '64 1 1'),
                        (-2, 'global_id 0', 'global_id 1'), (-2, '(lt ', '(le '),
                        (-2, 'y (add', 'x (add'), (-2, 'i32 0', 'i32 1'),
                        (-2, '(u32 1)) (u32 3)', '(u32 0)) (u32 3)'),
                        (-1, 'load x', 'load y'), (-1, ' (u32 0)) (add', ' (u32 1)) (add')]:
    mutate(plan, index, old, new)
# Even a coordinated change of proposed constants, stages and instructions
# must still agree with the graph.
check(header[:3] + ['6'] + header[4:] + [rows[0].replace(':7:', ':6:')] +
      rows[1:] + [code[0].replace('i32 7', 'i32 6')] + code[1:], False)
expr = f'(add (mul {load} (i32 0)) (i32 0))'
for n, gpu in [(0, True), (4294967295, True), (4294967295, False)]:
    groups = (n+31)//32 if gpu else n
    check(['scone2', f'{n},4,0:0,1:0,4:0:1,1:0,2:2:3', str(n), '0', '0', '0',
           f'2:0:0:{int(gpu)}:0:1:0:0:{int(gpu)}:{n}:{n}:0:{groups}',
           kernel(n, n, expr) if gpu else f'host {n} 0 {expr}'], not gpu or n == 0)
# Device tickets are global. Unrelated submissions can occur between 4 and 9.
events = ('w:0:12,r:0:12:0,w:1:12,r:1:12:0,w:2:12,g:4:2:1:0:1:1:1:32:1:1,g:9:1:2:4:1:1:1:32:1:1,'
          'c:4,c:9,r:2:4:9,s,d:0,d:1,d:2')
run = ['queue', events] + plan
check(run)
for old, new in [
    ('g:4:2:1:0', 'g:4:2:2:0'), ('g:9:1:2:4', 'g:9:1:2:0'),
    ('r:2:4:9', 'r:2:4:4'), ('w:1:12', 'w:1:8'), ('r:1:12:0,', ''),
    ('c:4,', ''), ('c:9,', ''), ('c:9', 'failed:9'), ('c:4,c:9', 'c:9,c:4'),
    ('c:9,r:2:4:9', 'r:2:4:9,c:9'), ('c:4', 'd:0,c:4'), ('s,', ''),
    ('s,d:0', 'd:0,s'), ('d:1', 'd:0'), (',d:2', ''), ('d:2', 'd:2,w:1:4'),
]:
    mutate(run, 1, old, new)
# The same total thread count with a different shape is not the same grid.
for shape in ['', ':2:1:1:16:1:1', ':1:1:1:16:2:1', ':1:1:1:16:1:2',
              ':1:2:1:32:1:1', ':1:1:2:32:1:1', ':0:1:1:32:1:1']:
    mutate(run, 1, ':1:1:1:32:1:1,', shape + ',')
for ticket in ['3', '4']:  # coordinated ticket and receipt changes
    check(['queue', events.replace(':9', ':' + ticket)] + plan, False)
mutate(run, -1, 'load x', 'load y')
check(['queue', 's,' * 196 + 's'] + plan, False)
# Empty maps have no submission, including on GPU.
empty = ['scone2', '0,4,0:0,1:0,4:0:1,1:0,2:2:3', '0', '0', '0', '0',
         '2:0:0:1:0:1:0:0:1:0:0:0:0', kernel(0, 0, expr)]
check(['queue', 'w:0:0,r:1:0:0,s,d:0,d:1'] + empty)
check(['queue', 'w:0:0,g:1:0:1:0:1:1:1:32:1:1,c:1,r:1:0:1,s,d:0,d:1'] + empty, False)
# Large grids remain symbolic. The largest aligned grid fits u32, one
# more active lane makes the rounded-up dispatch overflow.
for n in [33, 2**32-32, 2**32-31]:
    groups = (n+31)//32
    affine = ['scone2', f'{n},4,0:0,1:0,4:0:1,1:0,2:2:3', str(n), '0', '0', '0',
              f'2:0:0:1:0:1:0:0:1:{n}:{n}:0:{groups}', kernel(n, n, expr)]
    log = f'w:0:{4*n},g:5:0:1:0:{groups}:1:1:32:1:1,c:5,r:1:{4*n}:5,s,d:0,d:1'
    check(['queue', log] + affine, groups*32 < 2**32)
    check(['queue', log.replace(f':{groups}:1:1:32', ':1:1:1:32')] + affine, False)
print('Lean graph, code, dispatch geometry, queue lifetimes and u32 boundaries passed')
