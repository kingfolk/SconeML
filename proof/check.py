"""Replay and change graphs, plans, emitted instructions and queue traces."""
from pathlib import Path
import subprocess

binary = Path(__file__).resolve().parent / '.lake/build/bin/sconeml-proof'
count = 0


def check(args, accept=True):
    global count
    count += 1
    run = subprocess.run([binary, *args], text=True, capture_output=True, timeout=10)
    assert run.returncode in ((0,) if accept else (2, 3)), (args, run)
    assert run.stdout == (f'{args[0]} accepted\n' if accept else ''), run


def mutate(args, index, old, new):
    changed = args.copy()
    assert old in args[index], (args[index], old)
    changed[index] = args[index].replace(old, new, 1)
    check(changed, False)


# The reference texts are written again here, not taken from Lean or OCaml.
i = '(global_id 0)'


def load(k=0):
    return f'(load x{k} {i})'


def kernel(limits, guard, body):
    names = ''.join(f'(input x{k} i32)\n' for k in range(len(limits)))
    needs = ''.join(f'(requires (le (u32 {n}) (length x{k})))\n' for k, n in enumerate(limits))
    return f"""(kernel stage (group 32 1 1)
{names}(output y i32)
(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
{needs}(requires (le (u32 {guard}) (length y)))
(if (lt {i} (u32 {guard})) (then
(store y {i} {body})
))
)"""


def pair(n):
    def at(j):
        return f'(select (lt {j} (u32 {n})) (load x0 {j}) (i32 0))'
    left = f'(mul {i} (u32 2))'
    return f'(add {at(left)} {at(f"(add {left} (u32 1))")})'


def plan(graph, slot, shape, stages):
    return ['scone3', graph, str(slot), shape, *(s for s, _ in stages), *(c for _, c in stages)]


# sum (x * 7 + 5) of three elements. The host multiplies and adds in two
# stages, the GPU adds pairs. The second pass writes slot 1 again.
graph = '3;5;0:0,1:7,4:0:1,1:5,2:2:3,6:4'
stages = [('0:2:0:1:3:3:3:0:0', f'host 3 (mul {load()} (i32 7))'),
          ('0:4:0:2:3:3:3:1:1', f'host 3 (add {load()} (i32 5))'),
          ('1:5:1:1:3:2:1:2:2', kernel([3], 2, pair(3))),
          ('1:5:1:2:2:1:1:1:3', kernel([2], 1, pair(2)))]
good = plan(graph, 2, 's', stages)
check(good)
# Another topological order of the same graph, with the matching node IDs.
check(plan('3;5;1:5,1:7,0:0,4:2:1,2:3:0,6:4', 2, 's',
           [(stages[0][0].replace('0:2:', '0:3:', 1), stages[0][1]), *stages[1:]]))
for index, (stage, _) in enumerate(stages):
    fields = stage.split(':')
    for position, old in enumerate(fields):
        if position == 3 and index == 3:  # a fresh last destination, see below
            continue
        for new in {int(old) + 1, max(int(old) - 1, 0)} - {int(old)}:
            changed = fields.copy()
            changed[position] = str(new)
            mutate(good, 4+index, stage, ':'.join(changed))
check(plan(graph, 3, 's', stages[:3] + [(stages[3][0].replace('1:5:1:2', '1:5:1:3'), stages[3][1])]))
check(plan(graph, 2, 's', stages[:-1]), False)  # an unfinished sum
check(plan(graph, 2, '1', stages), False)  # a vector of one element is no scalar
check(plan(graph, 1, 's', stages), False)  # the slot of an intermediate sum
check(good[:-1], False)
check(['scone2'] + good[1:], False)
check(good[:4], False)
for old, new in [('3;5', '4;5'), ('3;5', 's;5'), ('3;5', '3;4'), ('3;5', '3,3;5'), ('0:0', '0:1'),
                 ('1:7', '1:6'), ('1:7', '1:4294967303'), ('4:0:1', '4:0:3'), ('4:0:1', '2:0:1'),
                 ('4:0:1', '3:0:1'), ('4:0:1', '4:2:1'), ('2:2:3', '2:2:1'), ('2:2:3', '2:5:3'),
                 ('6:4', '6:2'), ('6:4', '6:99'), ('6:4', '19:4'), (';0:0', ''), ('0:0', '0:0:0')]:
    mutate(good, 1, old, new)
for index, old, new in [(-4, 'host 3', 'host 2'), (-4, 'i32 7', 'i32 8'), (-4, 'x0', 'x1'),
                        (-3, 'add', 'mul'), (-3, 'add', 'sub'), (-2, '32 1 1', '64 1 1'),
                        (-2, 'global_id 0', 'global_id 1'), (-2, '(lt ', '(le '),
                        (-2, 'store y', 'store x0'), (-2, 'i32 0', 'i32 1'),
                        (-2, '(u32 1)) (u32 3)', '(u32 0)) (u32 3)'), (-2, '\n)', '\n) '),
                        (-1, 'load x0', 'load y'), (-1, '(le (u32 2)', '(le (u32 1)')]:
    mutate(good, index, old, new)
# A change of both constants and all instructions must still agree with the graph.
wrong = f'(sub (mul {load()} (i32 7)) (i32 5))'
fused = f'(add (mul {load()} (i32 7)) (i32 5))'
for body, accept in [(fused, True), (wrong, False), (fused.replace('7', '6'), False)]:
    rest = [('1:5:0:2:3:2:2:1:1', f'host 2 {pair(3)}'), ('1:5:0:1:2:1:1:2:2', f'host 1 {pair(2)}')]
    check(plan(graph, 1, 's', [('0:4:0:1:3:3:3:0:0', f'host 3 {body}'), *rest]), accept)

# (x - y) * (x - y) - sum x * s: a shared vector, a scalar in the middle, and
# the order of operands. Slots: x 0, y 1, s 2.
graph = '2,2,s;7;0:0,0:1,0:2,3:0:1,4:3:3,6:0,4:5:2,3:4:6'
last = f'(sub (mul {load()} {load()}) (mul (load x1 (u32 0)) (load x2 (u32 0))))'
stages = [('0:3:1:3:2:2:1:0:0:1:0', kernel([2, 2], 2, f'(sub {load(0)} {load(1)})')),
          ('1:5:1:4:2:1:1:0:0', kernel([2], 1, pair(2))),
          ('0:7:1:5:2:2:1:3:1:4:2:2:0', kernel([2, 1, 1], 2, last))]
several = plan(graph, 5, '2', stages)
check(several)
for stage, old, new in [(0, '0:0:1:0', '1:0:0:0'), (2, '3:1:4:2', '4:2:3:1'), (2, ':2:0', ''),
                        (2, '3:1', '3:0'), (2, '3:1', '0:0'), (2, '4:2', '3:1')]:
    mutate(several, 4+stage, old, new)
for old, new in [('(load x1 (u32 0))', load(1)), (load(), '(load x0 (u32 0))'), ('(sub', '(add')]:
    mutate(several, -1, old, new)
# The sum overwrites the difference that the last stage needs.
overwritten = [stages[0], (stages[1][0].replace('1:5:1:4', '1:5:1:3'), stages[1][1]),
               (stages[2][0].replace('4:2:2:0', '3:2:2:0'), stages[2][1])]
check(plan(graph, 5, '2', overwritten), False)
# Inputs stay as they are, and a stage never writes to a source.
check(plan(graph, 5, '2', [stages[0], (stages[1][0].replace('1:5:1:4', '1:5:1:2'), stages[1][1]),
                           stages[2]]), False)
check(plan(graph, 3, '2', stages[:2] + [(stages[2][0].replace('0:7:1:5', '0:7:1:3'), stages[2][1])]),
      False)
# Unequal lengths and a node that uses itself have no meaning.
check(plan('2,1;2;0:0,0:1,2:0:1', 2, '2',
           [('0:2:0:2:2:2:2:0:0:1:0', f'host 2 (add {load(0)} {load(1)})')]), False)
check(plan('2;1;0:0,2:1:0', 1, '2', [('0:1:0:1:2:2:2:0:0', f'host 2 (add {load(0)} {load(0)})')]), False)
# Nothing to do for an input, and no source for a constant.
check(plan('2;0;0:0', 0, '2', []))
check(plan('2;0;0:0', 1, '2', []), False)
check(plan(';0;1:4294967295', 0, 's', [('0:0:0:0:1:1:1', 'host 1 (i32 -1)')]))
check(plan('2,2;0;0:0,0:1', 1, '2', []), False)

# Device tickets are global. Unrelated submissions can occur between 4 and 9.
events = ('w:0:12,r:0:12:0,w:1:12,r:1:12:0,w:2:12,g:4:1:1:1:1:32:1:1:2:0,g:9:2:1:1:1:32:1:1:1:4,'
          'c:4,c:9,r:2:4:9,s,d:0,d:1,d:2')
run = ['queue', events] + good
check(run)
for old, new in [
    ('1:1:2:0', '1:1:2:4'), ('1:1:2:0', '1:1:0:0'), ('1:1:1:4', '1:1:1:0'), ('g:4:1:', 'g:4:2:'),
    ('r:2:4:9', 'r:2:4:4'), ('w:1:12', 'w:1:8'), ('r:1:12:0,', ''),
    ('c:4,', ''), ('c:9,', ''), ('c:9', 'failed:9'), ('c:4,c:9', 'c:9,c:4'),
    ('c:9,r:2:4:9', 'r:2:4:9,c:9'), ('c:4', 'd:0,c:4'), ('s,', ''),
    ('s,d:0', 'd:0,s'), ('d:1', 'd:0'), (',d:2', ''), ('d:2', 'd:2,w:1:4'), ('1:1:2:0', '1:1:2'),
]:
    mutate(run, 1, old, new)
# The same total thread count with a different shape is not the same grid.
for shape in ['', ':2:1:1:16:1:1', ':1:1:1:16:2:1', ':1:1:1:16:1:2',
              ':1:2:1:32:1:1', ':1:1:2:32:1:1', ':0:1:1:32:1:1']:
    mutate(run, 1, ':1:1:1:32:1:1', shape)
for ticket in ['3', '4']:  # coordinated ticket and receipt changes
    check(['queue', events.replace(':9', ':' + ticket).replace('c:9', 'c:' + ticket)
           .replace('g:9', 'g:' + ticket)] + good, False)
mutate(run, -1, 'load x0', 'load y')
check(['queue', 's,' * 2048 + 's'] + good, False)
# Every source has its own producer.
events = ('w:0:8,w:1:8,w:2:4,g:1:3:1:1:1:32:1:1:0:0:1:0,g:2:4:1:1:1:32:1:1:0:0,'
          'g:3:5:1:1:1:32:1:1:3:1:4:2:2:0,c:1,c:2,c:3,r:5:8:3,s,d:0,d:1,d:2,d:3,d:4,d:5')
run = ['queue', events] + several
check(run)
for old, new in [('3:1:4:2:2:0', '3:2:4:1:2:0'), ('3:1:4:2:2:0', '4:2:3:1:2:0'), ('3:1:4:2:2:0', '3:1:4:2'),
                 ('w:1:8,w:2:4', 'w:2:4,w:1:8'), ('w:2:4', 'w:2:8'), ('w:2:4,', '')]:
    mutate(run, 1, old, new)

# Large grids remain symbolic. The largest aligned grid fits u32, one more
# active lane makes the rounded-up dispatch overflow. Empty maps have no
# submission, including on GPU.
expr = f'(add (mul {load()} (i32 0)) (i32 0))'
for n, gpu in [(0, True), (0, False), (33, True), (2**32-32, True), (2**32-31, True),
               (2**32-1, True), (2**32-1, False), (2**32, False)]:
    groups = (n+31)//32 if gpu else n
    body = kernel([n], n, expr) if gpu else f'host {n} {expr}'
    one = plan(f'{n};4;0:0,1:0,4:0:1,1:0,2:2:3', 1, str(n), [(f'0:4:{int(gpu)}:1:{n}:{n}:{groups}:0:0', body)])
    fits = groups * (32 if gpu else 1) < 2**32
    check(one, fits)
    work = (f'g:5:1:{groups}:1:1:32:1:1:0:0,c:5,r:1:{4*n}:5' if gpu and n else
            f'r:1:{4*n}:0' if gpu else f'r:0:{4*n}:0,w:1:{4*n},r:1:{4*n}:0')
    log = f'w:0:{4*n},{work},s,d:0,d:1'
    check(['queue', log] + one, fits)
    if gpu and n:
        check(['queue', log.replace(f':{groups}:1:1:32', f':{groups+1}:1:1:32')] + one, False)
        check(['queue', log.replace('g:5:1', 'g:5:0')] + one, False)
print(f'Lean graph, plan, code, dispatch geometry, queue lifetimes and u32 boundaries: {count} checks passed')
