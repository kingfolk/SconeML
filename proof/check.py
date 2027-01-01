"""Replay and change graphs, plans, instructions, Metal sources and queue traces.

The package has this file. It runs with Python 3.9, which macOS has."""
from pathlib import Path
import importlib.util
import random
import re
import struct
import subprocess

binary = Path(__file__).resolve().parent / '.lake/build/bin/sconeml-proof'
count = 0
seen = []


def check(args, accept=True):
    global count
    count += 1
    run = subprocess.run([binary, *args], text=True, capture_output=True, timeout=10)
    assert run.returncode in ((0,) if accept else (2, 3)), (str(args)[:4000], run.returncode, run.stderr)
    seen.append((args, run.stdout or run.stderr))
    assert run.stdout == (f'{args[0]} accepted\n' if accept else ''), run.stdout


def mutate(args, index, old, new):
    changed = args.copy()
    assert old in args[index], (args[index], old)
    changed[index] = args[index].replace(old, new, 1)
    check(changed, False)


# The binding must contain the executor that the proofs are about. The package has
# the checker without the binding.
executor = Path(__file__).resolve().parent.parent / 'bindings/ocaml/lib/host_stage.ml'
if executor.exists():
    source = subprocess.run([binary, 'executor'], text=True, capture_output=True, check=True).stdout
    assert source == executor.read_text(), f'{executor} differs from the proven text'

# No file of the proofs adds an axiom, skips a proof or replaces what is compiled.
folder = Path(__file__).resolve().parent
for path in [folder / 'Main.lean', folder / 'Scone.lean', *folder.glob('Scone/*.lean')]:
    code = re.sub(r'/-.*?-/|--[^\n]*', '', path.read_text(), flags=re.S)
    word = re.search(r'\b(sorry|axiom|native_decide|ofReduceBool|implemented_by|extern|unsafe|partial|opaque|csimp|'
                     r'debug\.\w+|admit)\b', code)
    assert not word, f'{path.name} uses {word[0]}'

# The reference texts are written again here, not taken from Lean or OCaml.
i = '(global_id 0)'


def load(k=0):
    return f'(load x{k} {i})'


def hidden(bits):
    """An f32 number of a kernel. The Metal compiler does not learn that the second summand is zero."""
    return f'(bits f32 (add (u32 {bits}) (sub (group_count 1) (u32 1))))'


def tiles(n):
    return -(-n // 16)


def kernel(limits, guard, body, terms=None, element='i32', columns=0, types=None, output=None):
    """In tiles, the body is a function of a row and a column. Some buffers can have f16 numbers."""
    names = ''.join(f'(input x{k} {t})\n' for k, t in enumerate(types or [element] * len(limits)))
    needs = ''.join(f'(requires (le (u32 {n}) (length x{k})))\n' for k, n in enumerate(limits))
    zero = hidden(0) if element == 'f32' else '(i32 0)'
    active = guard

    def end(k):  # a sum is rounded when it is stored as an f16 number
        return f'(convert f16 (add total{k} {zero}))' if output == 'f16' else f'(add total{k} {zero})'
    if columns:
        rows, across = guard // columns, tiles(columns)
        active = 32 * tiles(rows) * across
        lanes = [(f'(add (add (mul (div {i} (u32 {32*across})) (u32 16)) '
                  f'(mul (div (rem {i} (u32 32)) (u32 8)) (u32 4))) (u32 {row}))',
                  f'(add (add (mul (rem (div {i} (u32 32)) (u32 {across})) (u32 16)) '
                  f'(mul (rem {i} (u32 8)) (u32 2))) (u32 {column}))') for row in range(4) for column in range(2)]
        bodies = [body(f'(rem {row} (u32 {rows}))', f'(rem {column} (u32 {columns}))') for row, column in lanes]
        stores = [f"""(if (and (lt {row} (u32 {rows})) (lt {column} (u32 {columns}))) (then
(store y (add (mul {row} (u32 {columns})) {column}) {end(k)})
))""" for k, (row, column) in enumerate(lanes)]
    else:
        bodies, stores = [body], [f'(store y {i} {end(0)})']
    lines = [f'(store y {i} {body})'] if terms is None else [
        *(f'(var total{k} {zero})' for k in range(len(bodies))),
        f'(for term (u32 0) (sub (u32 {terms}) (u32 1))',
        *(f'(set total{k} (add total{k} {value}))' for k, value in enumerate(bodies)), ')', *stores]
    store = re.sub(r'\(f32 0x([0-9a-f]{8})\)', lambda match: hidden(int(match[1], 16)), '\n'.join(lines))
    return f"""(kernel stage (group 32 1 1)
{names}(output y {output or element})
(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
{needs}(requires (le (u32 {guard}) (length y)))
(if (lt {i} (u32 {active})) (then
{store}
))
)"""


# The helpers of the backend, with the expressions that need them.
helper_texts = [
    (lambda text, divided, taken: 'k_int(' in text or divided or taken, """\
inline int k_int(uint x) { return as_type<int>(x); }
inline uint k_uint(int x) { return as_type<uint>(x); }
"""),
    (lambda text, divided, taken: 'k_minimum(' in text or 'k_maximum(' in text, """\
inline float k_flush(float x) {
  const uint bits = as_type<uint>(x);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? bits & 0x80000000u
                                                           : bits);
}
"""),
    (lambda text, divided, taken: divided, """\
// The Metal compiler divides before it tests a condition and then assumes that
// the divisor was valid. So the division never gets an invalid one, and masks
// instead of conditions correct its result.
inline uint k_div(uint a, uint b) {
  const uint zero = uint(b == 0u);
  return a / (b | zero) & (zero - 1u);
}
"""),
    (lambda text, divided, taken: taken, """\
inline uint k_rem(uint a, uint b) { return a % (b | uint(b == 0u)); }
"""),
    (lambda text, divided, taken: divided or taken, """\
inline int k_divisor(int b) { // 1 in place of 0 and -1
  const uint one = uint(b == 0 || b == -1);
  return k_int(k_uint(b) & (one - 1u) | one);
}
"""),
    (lambda text, divided, taken: divided, """\
inline int k_div(int a, int b) {
  const uint zero = uint(b == 0), minus = uint(b == -1);
  const uint result = k_uint(a / k_divisor(b));
  return k_int(((result ^ (0u - minus)) + minus) & (zero - 1u));
}
"""),
    (lambda text, divided, taken: taken, """\
inline int k_rem(int a, int b) { return a % k_divisor(b); }
"""),
    (lambda text, divided, taken: 'k_to_half(' in text, """\
// Values beyond the half range become infinite in the conversion too, but the
// Metal compiler drops a conversion to half and back where an integer parameter
// was converted to float before. The comparison keeps it.
inline half k_to_half(float x) {
  return fabs(x) >= 65520.0f ? half(copysign(INFINITY, x)) : half(x);
}
"""),
    (lambda text, divided, taken: 'k_min(' in text, """\
template <typename T> inline T k_min(T a, T b) { return b < a ? b : a; }
"""),
    (lambda text, divided, taken: 'k_max(' in text, """\
template <typename T> inline T k_max(T a, T b) { return a < b ? b : a; }
"""),
    (lambda text, divided, taken: 'k_minimum(' in text or 'k_maximum(' in text, """\
// Integers compare the bits, so that no order of floats is left to the Metal
// compiler: -0 is less than +0, and a NaN is the result.
inline float k_ordered(float a, float b, bool least) {
  const int x = as_type<int>(k_flush(a)), y = as_type<int>(k_flush(b));
  const int p = x ^ (x >> 31 & 0x7fffffff), q = y ^ (y >> 31 & 0x7fffffff);
  const bool first = least ? p < q : q < p;
  const bool nan = (x & 0x7fffffff) > 0x7f800000;
  const bool other = (y & 0x7fffffff) > 0x7f800000;
  return as_type<float>(nan || (first && !other) ? x : y);
}
"""),
    (lambda text, divided, taken: 'k_minimum(' in text, """\
inline float k_minimum(float a, float b) { return k_ordered(a, b, true); }
"""),
    (lambda text, divided, taken: 'k_maximum(' in text, """\
inline float k_maximum(float a, float b) { return k_ordered(a, b, false); }
""")]


def metal(code):
    """The Metal source of a stage, from its kernel text. A host stage has none."""
    if code.startswith('host '):
        return ''
    tokens = re.findall(r'[()]|[^\s()]+', code)
    symbols = dict(add='+', sub='-', mul='*')
    names = dict(i32='int', f32='float', f16='half')

    def tree(position):
        if tokens[position] != '(':
            return tokens[position], position+1
        items, position = [], position+1
        while tokens[position] != ')':
            item, position = tree(position)
            items.append(item)
        return items, position+1

    def value(e):  # type and text
        if e == 'term':
            return 'uint', f'v{sums}'
        if isinstance(e, str):
            return sum_type, f'v{e.removeprefix("total")}'
        if e == ['global_id', '0']:
            return 'uint', 'global_id.x'
        if e == ['group_count', '1']:
            return 'uint', 'group_count.y'
        op, *of = e
        if op == 'u32':
            return 'uint', f'{of[0]}u'
        if op == 'i32':
            return 'int', f'as_type<int>({int(of[0]) % 2**32}u)'
        if op == 'bits' and of[0] == 'f32':
            return 'float', f'as_type<float>({value(of[1])[1]})'
        if op == 'load':
            return types[int(of[0][1:])], f'a{of[0][1:]}[{value(of[1])[1]}]'
        if op == 'convert':
            kind, x = value(of[1])
            assert (of[0], kind) in (('f16', 'float'), ('f32', 'half')), e
            return names[of[0]], f'k_to_half({x})' if of[0] == 'f16' else f'float({x})'
        (kind, x), (_, y), *more = map(value, of)
        if op == 'lt':
            return 'bool', f'({x} < {y})'
        if op == 'and':
            return 'bool', f'({x} && {y})'
        if op == 'select':
            return more[0][0], f'({x} ? {y} : {more[0][1]})'
        assert not more, e
        if op in ('div', 'rem'):
            return 'uint', f'k_{op}({x}, {y})'
        if op in ('minimum', 'maximum'):
            return kind, f'k_{op[:3] if kind == "int" else op}({x}, {y})'
        return (kind, f'k_int(k_uint({x}) {symbols[op]} k_uint({y}))' if kind == 'int'
                else f'({x} {symbols[op]} {y})')

    items = tree(0)[0]
    types = [names[item[2]] for item in items if item[0] == 'input']
    number, = [names[item[2]] for item in items if item[0] == 'output']
    sum_type = 'float' if number == 'half' else number
    sources = len(types)
    _, condition, (_, *statements) = items[-1]
    sums = sum(statement[0] == 'var' for statement in statements)

    def lines(statement, indent):
        kind, *of = statement
        if kind == 'var':
            text = [f'{sum_type} {value(of[0])[1]} = {value(of[1])[1]};']
        elif kind == 'for':
            term, first, (sub, end, one), *body = of
            assert (term, sub, one) == ('term', 'sub', ['u32', '1']), statement
            name = f'v{sums}'
            text = [f'const uint {name}_end = {value(end)[1]};',
                    f'for (uint {name} = {value(first)[1]}; {name} < {name}_end; ++{name}) {{',
                    *(line for inner in body for line in lines(inner, '  ')), '}']
        elif kind == 'set':
            text = [f'{value(of[0])[1]} = {value(of[1])[1]};']
        elif kind == 'if':
            test, (then, *body) = of
            assert then == 'then', statement
            text = [f'if ({value(test)[1]}) {{', *(line for inner in body for line in lines(inner, '  ')), '}']
        else:
            assert (kind, of[0]) == ('store', 'y'), statement
            text = [f'a{sources}[{value(of[1])[1]}] = {value(of[2])[1]};']
        return [indent + line for line in text]

    stored = '\n'.join(line for statement in statements for line in lines(statement, '    '))
    divided, taken = 'k_div(' in stored, 'k_rem(' in stored
    helpers = ''.join(text for needed, text in helper_texts if needed(stored, divided, taken))
    inputs = ''.join(f'    device const {t} *a{k} [[buffer({k})]],\n' for k, t in enumerate(types))
    return f"""#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
{helpers}kernel void compute_kernel(
{inputs}    device {number} *a{sources} [[buffer({sources})]],
    constant uint *arguments [[buffer({sources+1})]],
    uint3 global_id [[thread_position_in_grid]],
    uint3 local_id [[thread_position_in_threadgroup]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 group_count [[threadgroups_per_grid]],
    uint local_index [[thread_index_in_threadgroup]]) {{
  if ({value(condition)[1]}) {{
{stored}
  }}
}}
"""


def pair(n, width=1, element='i32'):
    """One pass over the n terms of each of these sums. The last pass also adds zero."""
    zero = '(f32 0x00000000)' if element == 'f32' else '(i32 0)'

    def at(j):
        return f'(select (lt {j} (u32 {n*width})) (load x0 {j}) {zero})'
    left = f'(mul {i} (u32 2))' if width <= 1 else f'(add {i} (mul (div {i} (u32 {width})) (u32 {width})))'
    body = f'(add {at(left)} {at(f"(add {left} (u32 {width}))")})'
    return f'(add {body} {zero})' if n <= 2 else body


def plan(graph, slot, shape, stages, source='', element='i32'):
    return ['scone16', source, f'{element};{graph}', str(slot), shape, *(s for s, _ in stages), *(c for _, c in stages),
            *(metal(c) for _, c in stages)]


# sum (x * 7 + 5) of three elements. The host multiplies and adds in two
# stages, the GPU adds pairs. The second pass writes slot 1 again.
graph = '3;5;0:0,1:7,4:0:1,1:5,2:2:3,6:4'
stages = [('0:2:0:1:3:3:0:3:0:0', f'host i32 3 (mul {load()} (i32 7))'),
          ('0:4:0:2:3:3:0:3:1:1', f'host i32 3 (add {load()} (i32 5))'),
          ('1:5:1:1:3:2:0:1:2:2', kernel([3], 2, pair(3))),
          ('1:5:1:2:2:1:0:1:1:3', kernel([2], 1, pair(2)))]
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
            mutate(good, 5+index, stage, ':'.join(changed))
check(plan(graph, 3, 's', stages[:3] + [(stages[3][0].replace('1:5:1:2', '1:5:1:3'), stages[3][1])]))
check(plan(graph, 2, 's', stages[:-1]), False)  # an unfinished sum
check(plan(graph, 2, '1', stages), False)  # a vector of one element is no scalar
check(plan(graph, 1, 's', stages), False)  # the slot of an intermediate sum
check(good[:-1], False)
check(['scone7'] + good[1:], False)
check(['scone7'] + good[2:], False)  # without a source
check(good[:5], False)
for old, new in [('3;5', '4;5'), ('3;5', 's;5'), ('3;5', '3;4'), ('3;5', '3,3;5'), ('0:0', '0:1'),
                 ('1:7', '1:6'), ('1:7', '1:4294967303'), ('4:0:1', '4:0:3'), ('4:0:1', '2:0:1'),
                 ('4:0:1', '3:0:1'), ('4:0:1', '4:2:1'), ('2:2:3', '2:2:1'), ('2:2:3', '2:5:3'),
                 ('6:4', '6:2'), ('6:4', '6:99'), ('6:4', '19:4'), (';0:0', ''), ('0:0', '0:0:0')]:
    mutate(good, 2, old, new)
for index, old, new in [(-4, 'host i32 3', 'host i32 2'), (-4, 'i32 7', 'i32 8'), (-4, 'x0', 'x1'),
                        (-3, 'add', 'mul'), (-3, 'add', 'sub'), (-2, '32 1 1', '64 1 1'),
                        (-2, 'global_id 0', 'global_id 1'), (-2, '(lt ', '(le '),
                        (-2, 'store y', 'store x0'), (-2, 'i32 0', 'i32 1'),
                        (-2, '(u32 1)) (u32 3)', '(u32 0)) (u32 3)'), (-2, '\n)', '\n) '),
                        (-1, 'load x0', 'load y'), (-1, '(le (u32 2)', '(le (u32 1)')]:
    mutate(good, index-len(stages), old, new)
# The Metal source of both passes. A stage of the host has none.
for index, old, new in [
        (-1, 'k_uint(', 'k_int('), (-1, ' + k_uint', ' - k_uint'), (-1, '< 1u', '< 2u'), (-1, '< 1u', '<= 1u'),
        (-1, 'a1[global_id.x]', 'a0[global_id.x]'), (-1, 'a1[global_id.x]', 'a1[local_id.x]'),
        (-1, 'a1[global_id.x]', 'a1[global_id.y]'), (-1, '* 2u', '* 3u'), (-1, ' + 1u', ' + 0u'),
        (-1, '? a0', '? a1'), (-1, 'as_type<int>(0u)', 'as_type<int>(1u)'), (-1, ' < 2u) ?', ' <= 2u) ?'),
        (-1, 'as_type<int>(x)', 'int(x)'), (-1, 'as_type<uint>(x)', 'as_type<uint>(x + 1)'),
        (-1, 'const int *a0', 'const uint *a0'), (-1, '[[buffer(0)]]', '[[buffer(1)]]'),
        (-1, 'thread_position_in_grid', 'thread_position_in_threadgroup'), (-1, ';\n  }', ';\n\n  }'),
        (-1, 'FP_CONTRACT OFF', 'FP_CONTRACT OFF\n#define k_int k_uint'), (-2, '< 3u', '< 2u')]:
    mutate(good, index, old, new)
check(good[:-1] + [''], False)
check(good[:-3] + [good[-1]] + good[-2:], False)
# A change of both constants and all instructions must still agree with the graph.
wrong = f'(sub (mul {load()} (i32 7)) (i32 5))'
fused = f'(add (mul {load()} (i32 7)) (i32 5))'
for body, accept in [(fused, True), (wrong, False), (fused.replace('7', '6'), False)]:
    rest = [('1:5:0:2:3:2:0:2:1:1', f'host i32 2 {pair(3)}'), ('1:5:0:1:2:1:0:1:2:2', f'host i32 1 {pair(2)}')]
    check(plan(graph, 1, 's', [('0:4:0:1:3:3:0:3:0:0', f'host i32 3 {body}'), *rest]), accept)

# (x - y) * (x - y) - sum x * s: a shared vector, a scalar in the middle, and
# the order of operands. Slots: x 0, y 1, s 2.
graph = '2,2,s;7;0:0,0:1,0:2,3:0:1,4:3:3,6:0,4:5:2,3:4:6'
last = f'(sub (mul {load()} {load()}) (mul (load x1 (u32 0)) (load x2 (u32 0))))'
stages = [('0:3:1:3:2:2:0:1:0:0:1:0', kernel([2, 2], 2, f'(sub {load(0)} {load(1)})')),
          ('1:5:1:4:2:1:0:1:0:0', kernel([2], 1, pair(2))),
          ('0:7:1:5:2:2:0:1:3:1:4:2:2:0', kernel([2, 1, 1], 2, last))]
several = plan(graph, 5, '2', stages)
check(several)
for stage, old, new in [(0, '0:0:1:0', '1:0:0:0'), (2, '3:1:4:2', '4:2:3:1'), (2, ':2:0', ''),
                        (2, '3:1', '3:0'), (2, '3:1', '0:0'), (2, '4:2', '3:1')]:
    mutate(several, 5+stage, old, new)
for old, new in [('(load x1 (u32 0))', load(1)), (load(), '(load x0 (u32 0))'), ('(sub', '(add')]:
    mutate(several, -1-len(stages), old, new)
# The sum overwrites the difference that the last stage needs.
overwritten = [stages[0], (stages[1][0].replace('1:5:1:4', '1:5:1:3'), stages[1][1]),
               (stages[2][0].replace('4:2:2:0', '3:2:2:0'), stages[2][1])]
check(plan(graph, 5, '2', overwritten), False)
# Inputs stay as they are, and a stage never writes to a source.
check(plan(graph, 5, '2', [stages[0], (stages[1][0].replace('1:5:1:4', '1:5:1:2'), stages[1][1]),
                           stages[2]]), False)
check(plan(graph, 3, '2', stages[:2] + [(stages[2][0].replace('0:7:1:5', '0:7:1:3'), stages[2][1])]),
      False)
# A vector of one element is repeated. Other lengths and a node that uses itself
# have no meaning.
check(plan('2,1;2;0:0,0:1,2:0:1', 2, '2',
           [('0:2:0:2:2:2:0:2:0:0:1:0', f'host i32 2 (add {load(0)} {load(1)})')]), False)
check(plan('2,1;2;0:0,0:1,2:0:1', 2, '2',
           [('0:2:0:2:2:2:0:2:0:0:1:0', f'host i32 2 (add {load(0)} (load x1 (u32 0)))')]))
check(plan('4,2;2;0:0,0:1,2:0:1', 2, '4',
           [('0:2:0:2:4:4:0:4:0:0:1:0', f'host i32 4 (add {load(0)} (load x1 (rem {i} (u32 2))))')]), False)
check(plan('2;1;0:0,2:1:0', 1, '2', [('0:1:0:1:2:2:0:2:0:0', f'host i32 2 (add {load(0)} {load(0)})')]), False)
# Nothing to do for an input, and no source for a constant.
check(plan('2;0;0:0', 0, '2', []))
check(plan('2;0;0:0', 1, '2', []), False)
check(plan(';0;1:4294967295', 0, 's', [('0:0:0:0:1:1:0:1', 'host i32 1 (i32 -1)')]))
check(plan('2,2;0;0:0,0:1', 1, '2', []), False)

# The same plans with the program that was written. Names, scopes and functions
# must lead to the graph, and to nothing but the graph.
total = '(program (x) (sum (add (mul (var x) (int 7)) (int 5))))'
written = [total, '(program (y) (sum (add (mul (var y) (int 7)) (int 5))))',
           '(program (x) (let ((k (int 7)) (x (var x))) (sum (add (mul (var x) (var k)) (int 5)))))',
           '(program (x) (fun f (a b) (add (mul (var a) (var b)) (int 5)) (sum (call f (var x) (int 7)))))',
           '(program (x) (let ((k (int 5))) (fun f (a) (add (var a) (var k)) (let ((k (int 7)))'
           ' (sum (call f (mul (var x) (var k))))))))',
           '(program (x) (let ((_ (mul (var x) (int 7)))) (sum (add (mul (var x) (int 7)) (int 5)))))']
graph = '3;5;0:0,1:7,4:0:1,1:5,2:2:3,6:4'
stages = list(zip(good[5:9], good[9:13]))
for source in written:
    check(plan(graph, 2, 's', stages, source))
for old, new in [('int 7', 'int 6'), ('int 5', 'int 7'), ('mul', 'add'), ('add', 'sub'), ('(sum ', '('),
                 ('var x', 'var y'), ('(x)', '(x y)'), ('(x)', '()'), ('program', 'function'),
                 ('(mul (var x) (int 7))', '(mul (int 7) (var x))'), ('(int 5)', '(int 5) (int 5)'),
                 ('int 7', 'int 4294967303'), ('(int 5))))', '(int 5)))'), ('(int 5))))', '(int 5)))))')]:
    mutate(plan(graph, 2, 's', stages, total), 1, old, new)
for source in ['(program (x) (let ((k (int 7))) (sum (add (mul (var x) (int 7)) (int 5)))) (int 1))',
               # A function sees the names at its definition, not those at its call.
               '(program (x) (let ((k (int 7))) (fun f (a) (add (var a) (var k)) (let ((k (int 5)))'
               ' (sum (call f (mul (var x) (int 7))))))))',
               # Names that are bound together do not see each other.
               '(program (x) (let ((k (int 7)) (y (mul (var x) (var k)))) (sum (add (var y) (int 5)))))',
               '(program (x) (fun f (a) (call f (var a)) (sum (call f (var x)))))',
               '(program (x) (fun f (a) (add (var a) (int 5)) (sum (call f (mul (var x) (int 7)) (int 5)))))',
               '(program (x) (fun f (a) (var a) (sum (add (mul (var f) (int 7)) (int 5)))))',
               '(program (x) (sum (add (mul (call x) (int 7)) (int 5))))']:
    check(plan(graph, 2, 's', stages, source), False)
# A graph can compute a value twice. A dead node must have a meaning too.
twice = '2;4;0:0,1:3,4:0:1,4:0:1,2:2:3'
body = f'host i32 2 (add (mul {load()} (i32 3)) (mul {load()} (i32 3)))'
source = '(program (x) (let ((y (mul (var x) (int 3)))) (add (var y) (var y))))'
check(plan(twice, 1, '2', [('0:4:0:1:2:2:0:2:0:0', body)], source))
check(plan(twice + ',6:1', 1, '2', [('0:4:0:1:2:2:0:2:0:0', body)]))
check(plan(twice + ',6:1', 1, '2', [('0:4:0:1:2:2:0:2:0:0', body)], source), False)

# Views are other indices, on the host and on the GPU. x is 2x3x4, y has 3x1
# elements, and the result is the 4x3x2 tensor of transpose x * y + transpose x.
def element(shape, axes):
    """Where element i of the transposed tensor is, for axes that all stay apart."""
    strides = [1]*len(shape)
    for axis in reversed(range(len(shape)-1)):
        strides[axis] = strides[axis+1]*shape[axis+1]
    terms, inner = [], 1
    for position in reversed(range(len(axes))):
        axis = axes[position]
        term = i if inner == 1 else f'(div {i} (u32 {inner}))'
        if position:
            term = f'(rem {term} (u32 {shape[axis]}))'
        terms.append(term if strides[axis] == 1 else f'(mul {term} (u32 {strides[axis]}))')
        inner *= shape[axis]
    text = terms[0]
    for term in terms[1:]:
        text = f'(add {term} {text})'
    return text


x, y = f'(load x0 {element([2, 3, 4], [2, 1, 0])})', f'(load x1 (rem (div {i} (u32 2)) (u32 3)))'
form = '2x3x4,3x1;4;0:0,0:1,13:0:2:1:0,4:2:1,2:3:2'
body = f'(add (mul {x} {y}) {x})'
source = ('(program (x y) (let ((t (transpose (var x)))) (add (mul (var t) (var y)) (var t))))')
turned = [plan(form, 2, '4x3x2', [('0:4:0:2:24:24:0:24:0:0:1:0', f'host i32 24 {body}')], source),
          plan(form, 2, '4x3x2', [('0:4:1:2:24:24:0:1:0:0:1:0', kernel([24, 3], 24, body))], source)]
for args in turned:
    check(args)
    for index, old, new in [
            (1, '(transpose (var x))', '(transpose (2 1 0) (var x))'),
            (1, '(transpose (var x))', '(transpose (-1 1 -3) (var x))')]:
        changed = args.copy()
        changed[index] = args[index].replace(old, new)
        check(changed)
    for index, old, new in [
            (1, '(transpose (var x))', '(transpose (2 0 1) (var x))'), (1, '(transpose (var x))', '(var x)'),
            (1, '(transpose (var x))', '(reshape (4 3 2) (var x))'), (1, '(transpose (var x))', '(transpose () (var x))'),
            (1, '(transpose (var x))', '(transpose (2 1 0 0) (var x))'),
            (2, '2x3x4', '2x4x3'), (2, '2x3x4', '24'), (2, '2x3x4', '2x3x04'), (2, '2x3x4', '2x3x'),
            (2, '3x1', '1x3'), (2, '3x1', '3'), (2, '3x1', '3x1x1'), (2, '2:1:0,', '1:2:0,'), (2, '2:1:0,', '2:1,'),
            (2, '2:1:0,', '2:1:1,'), (2, '2:1:0,', '2:1:3,'), (2, '13:0:2:1:0', '14:0:4:3:2'),
            (2, '13:0:2:1:0', '25:0:4:3:2'), (2, '13:0:2:1:0', '0:0'),
            (4, '4x3x2', '2x3x4'), (4, '4x3x2', '24'), (4, '4x3x2', '4x3x2x1'),
            (6, '(u32 12)', '(u32 11)'), (6, '(rem', '(div'), (6, '(div', '(rem'), (6, '(u32 6)', '(u32 5)'),
            (6, '(u32 3)', '(u32 4)'), (6, 'x1', 'x0')]:
        mutate(args, index, old, new)
for old, new in [('k_div(global_id.x, 6u)', 'global_id.x / 6u'), ('b | zero', 'b'), ('zero - 1u', '1u - zero'),
                 ('a % (b', 'a / (b'), ('// The Metal', '// the Metal'), ('b == -1', 'b == 1'), ('k_rem(', 'k_div(')]:
    mutate(turned[1], 7, old, new)
# An identity needs no arithmetic, and a repeated or an empty tensor has other bounds.
for form, shape, size, at in [
        ('2x3;1;0:0,14:0:3:2', '3x2', 6, i), ('2x3;1;0:0,13:0:0:1', '2x3', 6, i),
        ('1x3;1;0:0,13:0:1:0', '3x1', 3, i), ('3;1;0:0,25:0:3', '3', 3, i),
        ('3;1;0:0,25:0:2:3', '2x3', 6, f'(rem {i} (u32 3))'), ('3x1;1;0:0,25:0:3:2', '3x2', 6, f'(div {i} (u32 2))'),
        ('s;1;0:0,25:0:3', '3', 3, '(u32 0)'), ('1x1;1;0:0,14:0', 's', 1, i),
        ('0x3;1;0:0,13:0:1:0', '3x0', 0, '(u32 0)')]:
    stage = f'0:1:0:1:{size}:{size}:0:{size}:0:0'
    check(plan(form, 1, shape, [(stage, f'host i32 {size} (load x0 {at})')]))
    if size > 1:
        other = '(u32 0)' if at != '(u32 0)' else i
        check(plan(form, 1, shape, [(stage, f'host i32 {size} (load x0 {other})')]), False)
for form, shape, size in [('2x3;1;0:0,14:0:3:3', '3x3', 9), ('2x3;1;0:0,25:0:3:2', '3x2', 6),
                            ('2x3;1;0:0,25:0:3', '3', 3), ('2x3;1;0:0,13:0:1:1', '3x3', 9)]:
    check(plan(form, 1, shape, [(f'0:1:0:1:{size}:{size}:0:{size}:0:0', f'host i32 {size} {load()}')]), False)
# A sum of all elements needs its operand in a slot.
rows = '2x2;2;0:0,13:0:1:0,6:1'
passes = [('1:2:0:2:4:2:0:2:1:1', f'host i32 2 {pair(4)}'), ('1:2:0:1:2:1:0:1:2:2', f'host i32 1 {pair(2)}')]
check(plan(rows, 1, 's', [('0:1:0:1:4:4:0:4:0:0', f'host i32 4 (load x0 {element([2, 2], [1, 0])})'), *passes]))
check(plan(rows, 2, 's', [('1:2:0:1:4:2:0:2:0:0', passes[0][1]), ('1:2:0:2:2:1:0:1:1:1', passes[1][1])]), False)
check(plan('2x2;1;0:0,6:0:0', 2, 's', [('1:1:0:1:4:2:0:2:0:0', passes[0][1]), ('1:1:0:2:2:1:0:1:1:1', passes[1][1])]),
      False)

# Sums along an axis, of x + 7 with x of 2x3x4 elements: one thread for each
# element of the result, and the number of terms where a pass has its length.
def along(axis):
    if axis == 0:
        return f'(add {i} (mul term (u32 12)))'
    if axis == 2:
        return f'(add (mul {i} (u32 4)) term)'
    return f'(add (add (mul (div {i} (u32 4)) (u32 12)) (rem {i} (u32 4))) (mul term (u32 4)))'


for axis, shape, guard, terms in [(0, '3x4', 12, 2), (1, '2x4', 8, 3), (2, '2x3', 6, 4)]:
    form = f'2x3x4;3;0:0,1:7,2:0:1,6:2:{axis}'
    body = f'(add (load x0 {along(axis)}) (i32 7))'
    source = f'(program (x) (sum ({axis}) (add (var x) (int 7))))'
    for args in [plan(form, 1, shape, [(f'2:3:0:1:{terms}:{guard}:0:{guard}:0:0', f'host i32 {guard} sum {terms} {body}')], source),
                 plan(form, 1, shape, [(f'2:3:1:1:{terms}:{guard}:0:1:0:0', kernel([24], guard, body, terms))], source)]:
        check(args)
        changed = args.copy()
        changed[1] = source.replace(f'({axis})', f'({axis-3})')
        check(changed)
        for index, old, new in [
                (1, f'({axis})', f'({(axis+1) % 3})'), (1, f'({axis})', '(3)'), (1, f'({axis})', '(-4)'),
                (1, f'({axis}) ', ''), (1, f'({axis})', f'({axis}) keep'), (1, f'({axis})', f'{axis}'),
                (1, f'({axis})', f'({axis} {axis})'), (1, f'({axis})', '()'),
                (2, f'6:2:{axis}', f'6:2:{(axis+1) % 3}'), (2, f'6:2:{axis}', '6:2'), (2, f'6:2:{axis}', '6:2:3'),
                (2, f'6:2:{axis}', f'6:2:{axis}:0'), (2, '2x3x4', '4x3x2'), (4, shape, shape + 'x1'),
                (5, '2:3:', '0:3:'), (5, '2:3:', '1:3:'), (5, '2:3:', '3:3:'), (5, '2:3:', '2:2:'),
                (5, f':1:{terms}:', f':1:{terms+1}:'), (5, f':1:{terms}:', f':1:{terms-1}:'),
                (5, f':{guard}:', f':{guard-1}:'), (6, 'term', '(u32 0)'), (6, 'i32 7', 'i32 8'),
                (6, '(u32 4)' if axis else '(u32 12)', '(u32 3)')]:
            mutate(args, index, old, new)
    for old, new in [(f'sum {terms} ', ''), (f'sum {terms}', f'sum {terms-1}'), (f'sum {terms}', f'sum 0{terms}'),
                     (f'sum {terms}', f'sum -{terms}'), ('sum', 'max'), (f'sum {terms} ', f'sum {terms}  ')]:
        mutate(plan(form, 1, shape, [(f'2:3:0:1:{terms}:{guard}:0:{guard}:0:0', f'host i32 {guard} sum {terms} {body}')]), 6, old, new)
    for index, old, new in [
            (6, '(i32 0)', '(i32 1)'), (6, '(for term (u32 0)', '(for term (u32 1)'), (6, '(sub ', '(add '),
            (6, 'add total0', 'sub total0'), (6, 'set total0 (add total0', 'set total0 (add (i32 0)'),
            (6, '(store y (global_id 0) (add total0 (i32 0)))', '(store y (global_id 0) total0)'),
            (6, '(store y (global_id 0) (add total0', '(store y (global_id 0) (add (i32 0)'), (6, '(u32 1))\n(set', '(u32 0))\n(set'),
            (7, 'int v0 = as_type<int>(0u)', 'int v0 = as_type<int>(1u)'), (7, 'uint v1 = 0u', 'uint v1 = 1u'),
            (7, 'v1 < v1_end', 'v1 <= v1_end'), (7, '++v1', '--v1'), (7, f'v1_end = {terms}u', f'v1_end = {terms+1}u'),
            (7, 'v0 = k_int(k_uint(v0) +', 'v0 = k_int(k_uint(v0) -'), (7, '] = k_int(k_uint(v0)', '] = k_int(k_uint(0)'),
            (7, '] = k_int(k_uint(v0) + k_uint(as_type<int>(0u)))', '] = v0'), (7, 'k_uint(v0)', 'k_uint(0)'), (7, '\n    }', '\n    '), (7, 'int v0', 'uint v0')]:
        mutate(args, index, old, new)
# A sum that keeps its axis is a sum and a reshape. All elements of the only axis
# of a vector have the halving passes, or one thread for them all.
kept = plan('2x3;2;0:0,6:0:1,14:1:2:1', 2, '2x1',
            [('2:1:0:1:3:2:0:2:0:0', f'host i32 2 sum 3 (load x0 (add (mul {i} (u32 3)) term))'),
             ('0:2:0:2:2:2:0:2:1:1', f'host i32 2 {load()}')], '(program (x) (sum (1) keep (var x)))')
check(kept)
for index, old, new in [(1, ' keep', ''), (1, '(1)', '(0)'), (1, '(1) ', ''), (2, '14:1:2:1', '14:1:1:2'),
                        (2, '14:1:2:1', '25:1:2:1')]:
    mutate(kept, index, old, new)
check(plan('4;1;0:0,6:0:0', 1, 's', [('2:1:0:1:4:1:0:1:0:0', 'host i32 1 sum 4 (load x0 term)')]))
check(plan('4;1;0:0,6:0', 1, 's', [('2:1:0:1:4:1:0:1:0:0', 'host i32 1 sum 4 (load x0 term)')]), False)
# No terms give zeros, and no elements need no thread. Numbers of terms are signed in Metal.
for form, shape, terms, guard, at, accept in [
        ('3x0;1;0:0,6:0:1', '3', 0, 3, 'term', True), ('0x3;1;0:0,6:0:1', '0', 3, 0, 'term', True),
        (f'1x{2**31-1};1;0:0,6:0:1', '1', 2**31-1, 1, 'term', True), (f'1x{2**31};1;0:0,6:0:1', '1', 2**31, 1, 'term', False),
        (f'{2**16}x{2**16-1};1;0:0,6:0:0', f'{2**16-1}', 2**16, 2**16-1, f'(add {i} (mul term (u32 {2**16-1})))', True),
        (f'{2**16}x{2**16};1;0:0,6:0:0', f'{2**16}', 2**16, 2**16, f'(add {i} (mul term (u32 {2**16})))', True),
        (f'{2**16+1}x{2**16};1;0:0,6:0:0', f'{2**16}', 2**16+1, 2**16, f'(add {i} (mul term (u32 {2**16})))', False)]:
    size = eval(form.split(';')[0].replace('x', '*'))
    for gpu in [0, 1]:
        body = f'(load x0 {at})'
        text = kernel([size], guard, body, terms) if gpu else f'host i32 {guard} sum {terms} {body}'
        check(plan(form, 1, shape, [(f'2:1:{gpu}:1:{terms}:{guard}:0:{(guard+31)//32 if gpu else guard}:0:0', text)]), accept)

# Programs of f32: x * 0.5 - y. Literals are bits, and only the type differs.
form = '2,2;4;0:0,0:1,1:1056964608,4:0:2,3:3:1'
source = '(program (x y) (sub (mul (var x) (f32 3f000000)) (var y)))'
body = f'(sub (mul {load()} (f32 0x3f000000)) {load(1)})'
floats = [plan(form, 2, '2', [('0:4:0:2:2:2:0:2:0:0:1:0', f'host f32 2 {body}')], source, 'f32'),
          plan(form, 2, '2', [('0:4:1:2:2:2:0:1:0:0:1:0', kernel([2, 2], 2, body, element='f32'))], source, 'f32')]
for args, literal in zip(floats, ['(f32 0x3f000000)', hidden(0x3f000000)]):
    check(args)
    mutate(args, 6, literal, '(i32 1056964608)')
    for index, old, new in [
            (1, 'f32 3f000000', 'f32 3f000001'), (1, 'f32 3f000000', 'f32 3F000000'), (1, 'f32 3f000000', 'f32 0x3f000000'),
            (1, 'f32 3f000000', 'f32 3f00000'), (1, 'f32 3f000000', 'int 1056964608'), (1, 'f32 3f000000', 'int 0'),
            (1, '(mul (var x) (f32 3f000000))', '(mul (f32 3f000000) (var x))'),
            (2, 'f32;', 'i32;'), (2, 'f32;', 'f16;'), (2, 'f32;', ''), (2, 'f32;', 'f32;;'), (2, '8,4', '9,4'),
            (6, 'f32', 'i32')]:
        mutate(args, index, old, new)
for new in ['0x3f000001', '3f000000', '0x3F000000']:
    mutate(floats[0], 6, '0x3f000000', new)
# The kernel hides the number, so that no compiler can leave out an operation with it.
half = hidden(0x3f000000)
for old, new in [(half, '(f32 0x3f000000)'), (half, hidden(0x3f000001)), (half, half.replace('bits f32', 'bits i32')),
                 (half, half.replace('group_count', 'group_id')), (half, half.replace('group_count 1', 'group_count 0')),
                 (half, half.replace('(sub (group_count 1) (u32 1))', '(u32 0)')), (half, half.replace('sub', 'add'))]:
    mutate(floats[1], 6, old, new)
half = 'as_type<float>((1056964608u + (group_count.y - 1u)))'
for old, new in [('const float *a0', 'const int *a0'), ('device float *a2', 'device int *a2'), ('as_type<float>', 'as_type<int>'),
                 (half, '0.5f'), (half, 'as_type<float>(1056964608u)'), ('group_count.y', 'group_count.x'), (' * ', ' + '), ('FP_CONTRACT OFF', 'FP_CONTRACT ON'),
                 (f'((a0[global_id.x] * {half}) - a1[global_id.x])', f'fma(a0[global_id.x], {half}, -a1[global_id.x])')]:
    mutate(floats[1], 7, old, new)
# Conversions: to_f32 (to_f16 (x * y)) + x, in one stage and with the f16 numbers in slot 2.
form = '3,3;5;0:0,0:1,4:0:1,27:2:2,27:3:1,2:4:0'
source = '(program (x y) (add (cast f32 (cast f16 (mul (var x) (var y)))) (var x)))'
narrowed = f'(convert f16 (mul {load()} {load(1)}))'
fused, last = f'(add (convert f32 {narrowed}) {load()})', f'(add (convert f32 {load()}) {load(1)})'
whole = [plan(form, 2, '3', [('0:5:0:2:3:3:0:3:0:0:1:0', f'host f32 3 {fused}')], source, 'f32'),
         plan(form, 2, '3', [('0:5:1:2:3:3:0:1:0:0:1:0', kernel([3, 3], 3, fused, element='f32'))], source, 'f32')]
for args in whole:
    check(args)
    for index, old, new in [
            (1, 'cast f32 (cast f16', 'cast f16 (cast f32'), (1, '(cast f16 (mul (var x) (var y)))', '(mul (var x) (var y))'), (1, 'cast f16', 'cast i32'),
            (1, 'cast f16', 'cast'), (1, '(mul (var x) (var y))', '(mul (cast f16 (var x)) (cast f16 (var y)))'), (1, 'f16', 'f8'),
            (2, '27:2:2', '27:2:1'), (2, '27:2:2', '27:2:0'), (2, '27:2:2', '27:2'), (2, '27:2:2', '27:2:02'), (2, '27:3:1', '27:3:2'),
            (2, '27:2:2', '27:1:2'), (2, '2:4:0', '2:3:0'), (2, '2:4:0', '2:2:0'), (2, '27:3:1', '14:3:3'), (2, 'f32;', 'i32;'),
            (6, 'convert f16', 'convert f32'), (6, 'convert f32', 'convert f16'), (6, narrowed, narrowed[len('(convert f16 '):-1]),
            (6, f'(convert f32 {narrowed})', narrowed[len('(convert f16 '):-1]), (6, 'f32', 'f16')]:
        mutate(args, index, old, new)
helper = 'return fabs(x) >= 65520.0f ? half(copysign(INFINITY, x)) : half(x);'
for old, new in [('float(k_to_half((a0[global_id.x] * a1[global_id.x])))', '(a0[global_id.x] * a1[global_id.x])'), (' = (float(', ' = (half('),
                 ('(float(k_to_half(', '(float(half('), ('65520.0f', '65519.0f'), ('>= 65520', '> 65520'), ('fabs(x)', 'x'),
                 ('copysign(INFINITY, x)', 'INFINITY'), (helper, 'return half(x);'), ('float *a2', 'half *a2'), ('const float *a0', 'const half *a0')]:
    mutate(whole[1], 7, old, new)
split = []
for gpu in [0, 1]:
    texts = ([kernel([3, 3], 3, narrowed, element='f32', output='f16'), kernel([3, 3], 3, last, element='f32', types=['f16', 'f32'])]
             if gpu else [f'host f16 3 {narrowed}', f'host f32 3 {last}'])
    groups = 1 if gpu else 3
    split.append(plan(form, 3, '3', [(f'0:3:{gpu}:2:3:3:0:{groups}:0:0:1:0', texts[0]), (f'0:5:{gpu}:3:3:3:0:{groups}:2:1:0:0', texts[1])], source, 'f32'))
    check(split[gpu])
    for index, old, new in [(7, 'f16', 'f32'), (7, 'f16', 'i32'), (7, '(convert f16 ', '('), (8, '(convert f32 (load x0 (global_id 0)))', load()),
                            (8, 'convert f32', 'convert f16'), (8, 'x0', 'x1'), (5, '0:3:', '0:2:'), (2, '27:3:1,2:4:0', '27:3:1,2:3:0')]:
        mutate(split[gpu], index, old, new)
for index, old, new in [(7, '(output y f16)', '(output y f32)'), (8, '(input x0 f16)', '(input x0 f32)'), (8, '(input x1 f32)', '(input x1 f16)'),
                        (9, 'half *a2', 'float *a2'), (9, 'k_to_half(', 'half('), (10, 'const half *a0', 'const float *a0'), (10, 'float(a0', '(a0')]:
    mutate(split[1], index, old, new)
# The f16 numbers have 6 bytes, and their place ends where the next can begin.
blocks = 'm:0:0:12:0,m:1:12:12:0,m:2:24:6:0,m:3:32:12:0,'
turns = ['w:0:12,w:1:12,r:0:12:0,r:1:12:0,w:2:6,r:2:6:0,r:0:12:0,w:3:12,r:3:12:0,s,d:0,d:1,d:2,d:3',
         'w:0:12,w:1:12,g:4:2:1:1:1:32:1:1:0:0:1:0,g:5:3:1:1:1:32:1:1:2:4:0:0,c:4,c:5,r:3:12:5,s,d:0,d:1,d:2,d:3']
for args, turn in zip(split, turns):
    run = ['queue', blocks + turn] + args
    check(run)
    for old, new in [('m:2:24:6', 'm:2:24:4'), ('m:2:24:6', 'm:2:20:6'), ('m:2:24:6', 'm:2:28:6'), ('m:2:24:6', 'm:2:26:6'), ('m:2:24:6', 'm:2:32:6'),
                     ('m:3:32:12', 'm:3:28:12'), ('m:3:32:12', 'm:3:32:6'), ('m:0:0:12', 'm:0:0:6'), ('m:1:12:12', 'm:1:6:12')]:
        mutate(run, 1, old, new)
for old, new in [('w:2:6', 'w:2:12'), ('r:2:6:0', 'r:2:12:0'), ('w:2:6', 'w:2:3'), ('r:0:12:0,w:3', 'r:0:6:0,w:3'), ('w:3:12', 'w:3:6')]:
    mutate(['queue', blocks + turns[0]] + split[0], 1, old, new)
# Two slots for four stages, each with f16 and then f32 numbers, or the other way.
form = '3,3;7;0:0,0:1,27:0:2,27:2:1,4:3:1,27:4:2,27:5:1,2:6:1'
source = '(program (x y) (add (cast f32 (cast f16 (mul (cast f32 (cast f16 (var x))) (var y)))) (var y)))'
chain = [('0:2:0:2:3:3:0:3:0:0', f'host f16 3 (convert f16 {load()})'),
         ('0:4:0:3:3:3:0:3:2:1:1:0', f'host f32 3 (mul (convert f32 {load()}) {load(1)})'),
         ('0:5:0:2:3:3:0:3:3:2', f'host f16 3 (convert f16 {load()})'),
         ('0:7:0:3:3:3:0:3:2:3:1:0', f'host f32 3 (add (convert f32 {load()}) {load(1)})')]
reused = plan(form, 3, '3', chain, source, 'f32')
check(reused)
turn = ('m:0:0:12:0,m:1:12:12:0,m:2:24:8:0,m:3:32:12:0,w:0:12,w:1:12,r:0:12:0,w:2:6,r:2:6:0,r:1:12:0,w:3:12,r:3:12:0,w:2:6,r:2:6:0,r:1:12:0,'
        'w:3:12,r:3:12:0,s,d:0,d:1,d:2,d:3')
check(['queue', turn] + reused)
for old, new in [('m:3:32:12', 'm:3:32:8'), ('m:3:32:12', 'm:3:28:12'), ('r:3:12:0,w:2', 'r:3:6:0,w:2')]:
    mutate(['queue', turn] + reused, 1, old, new)
mixed = [(f'0:{node}:0:{slot}:3:3:0:3:{at}', code) for node, slot, at, code in [
    (2, 2, '0:0', chain[0][1]), (4, 2, '2:1:1:0', chain[1][1]), (5, 3, '2:2', chain[2][1]), (7, 2, '3:3:1:0', chain[3][1])]]
check(plan(form, 2, '3', mixed, source, 'f32'), False)  # f32 numbers over the f16 numbers that the same stage reads
# What the types do not allow, with the code that it would have: an f16 result, an f16 sum, f16 terms, and a
# conversion to the type that the numbers have.
for form, code, slot in [
        ('3;1;0:0,27:0:2', f'host f16 3 (convert f16 {load()})', 1), ('3;1;0:0,27:0:1', f'host f32 3 {load()}', 1),
        ('3;3;0:0,27:0:2,2:1:1,27:2:1', f'host f32 3 (convert f32 (add (convert f16 {load()}) (convert f16 {load()})))', 1),
        ('3;2;0:0,27:0:2,2:1:0', f'host f32 3 (add (convert f16 {load()}) {load()})', 1)]:
    stage = f'0:{form.count(",")}:0:{slot}:3:3:0:3:0:0'
    check(plan(form, slot, '3', [(stage, code)], element='f32'), False)
check(plan('3;2;0:0,27:0:2,27:1:1', 1, '3', [('0:2:0:1:3:3:0:3:0:0', f'host f32 3 (convert f32 (convert f16 {load()}))')], element='f32'))
# Only what moves numbers can be between two conversions.
turned = '(add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3)))'
for node, code, accept in [('13:1:1:0', f'host f32 6 (convert f32 (convert f16 (load x0 {turned})))', True),
                           ('13:1:1:0', f'host f32 6 (load x0 {turned})', False), ('14:1:3:2', f'host f32 6 (convert f32 (convert f16 {load()}))', True)]:
    check(plan(f'2x3;3;0:0,27:0:2,{node},27:2:1', 1, '3x2', [('0:3:0:1:6:6:0:6:0:0', code)], element='f32'), accept)
# The extrema are the same operations for both types, but not in a shader.
for element, literal, zero, six in [('i32', 'int', 0, 6), ('f32', 'f32', '00000000', '40c00000')]:
    bits = 6 if element == 'i32' else 0x40c00000
    form = f'2;4;0:0,1:0,9:0:1,1:{bits},8:2:3'
    source = f'(program (x) (minimum (maximum (var x) ({literal} {zero})) ({literal} {six})))'
    def clamp(gpu):
        least, greatest = [(hidden(k) if gpu else f'(f32 0x{k:08x})') if element == 'f32' else f'(i32 {k})' for k in (0, bits)]
        return f'(minimum (maximum {load()} {least}) {greatest})'
    clamps = [plan(form, 1, '2', [('0:4:0:1:2:2:0:2:0:0', f'host {element} 2 {clamp(False)}')], source, element),
              plan(form, 1, '2', [('0:4:1:1:2:2:0:1:0:0', kernel([2], 2, clamp(True), element=element))], source, element)]
    for args in clamps:
        check(args)
        for index, old, new in [(1, 'minimum', 'maximum'), (1, 'maximum', 'minimum'), (1, 'minimum', 'min'), (1, 'maximum', 'add'),
                                (2, '9:0:1', '8:0:1'), (2, '8:2:3', '9:2:3'), (2, '9:0:1', '10:0:1'), (2, '9:0:1', '9:1:0'),
                                (2, '8:2:3', '7:2:3'), (2, '9:0:1', '9:0'), (6, 'minimum', 'maximum'), (6, 'minimum', 'min'),
                                (6, 'maximum', 'max'), (6, 'maximum', 'sub')]:
            mutate(args, index, old, new)
    names = ('k_min', 'k_max') if element == 'i32' else ('k_minimum', 'k_maximum')
    for old, new in [(f' = {names[0]}(', f' = {names[1]}('), (f'{names[1]}(a0', f'{names[0]}(a0'), (f'{names[1]}(a0', 'max(a0'),
                     *([('b < a ? b : a', 'a < b ? b : a'), ('a < b ? b : a', 'a > b ? b : a')] if element == 'i32' else
                       [('b, true', 'b, false'), ('b, false', 'b, true'), ('least ? p < q', 'least ? p > q'), ('k_flush(a)', 'a'),
                        ('? bits & 0x80000000u', '? 0u'), ('nan ||', ''), (' && !other', ''), ('0x7f800000;\n  const', '0x7f800001;\n  const')])]:
        mutate(clamps[1], 7, old, new)
# The order of f32 operations is that of the program. In i32 the check is the same.
for element in ['i32', 'f32']:
    form = '2,2,2;4;0:0,0:1,0:2,2:0:1,2:3:2'
    for body, accept in [(f'(add (add {load(0)} {load(1)}) {load(2)})', True), (f'(add {load(0)} (add {load(1)} {load(2)}))', False),
                         (f'(add {load(2)} (add {load(0)} {load(1)}))', False)]:
        check(plan(form, 3, '2', [('0:4:0:3:2:2:0:2:0:0:1:0:2:0', f'host {element} 2 {body}')], element=element), accept)
    # The zeros of f32 are two numbers, and neither is a neutral operand of a sum.
    for body, accept in [(f'(add {load()} ({element} {"0x00000000" if element == "f32" else 0}))', True), (load(), False)]:
        check(plan('2;2;0:0,1:0,2:0:1', 1, '2', [('0:2:0:1:2:2:0:2:0:0', f'host {element} 2 {body}')], element=element), accept)
# The terms of a sum may be added one by one in i32 only. The order of f32 is that of
# passes over neighbours, which add zero at the end.
for element in ['i32', 'f32']:
    accept = element == 'i32'
    rows = f'(load x0 (add (mul {i} (u32 3)) term))'
    check(plan('2x3;1;0:0,6:0:1', 1, '2', [('2:1:0:1:3:2:0:2:0:0', f'host {element} 2 sum 3 {rows}')], element=element), accept)
    check(plan('2x3;1;0:0,6:0:1', 1, '2', [('2:1:1:1:3:2:0:1:0:0', kernel([6], 2, rows, 3, element))], element=element), accept)
    zero, wrong = ('(i32 0)', '(f32 0x00000000)') if accept else ('(f32 0x00000000)', '(i32 0)')
    first, last = pair(4, element=element), pair(2, element=element)
    for gpu in [False, True]:
        def halves(first=first, last=last, fields=('1:1', '4:2', '2:1', '0:0', '1:1')):
            node, a, b, x, y = fields
            texts = ([kernel([4], 2, first, element=element), kernel([2], 1, last, element=element)] if gpu else
                     [f'host {element} 2 {first}', f'host {element} 1 {last}'])
            return plan('4;1;0:0,6:0', 2, 's', [(f'{node}:{int(gpu)}:1:{a}:0:{1 if gpu else 2}:{x}', texts[0]),
                                                (f'{node}:{int(gpu)}:2:{b}:0:1:{y}', texts[1])], element=element)
        check(halves())
        for first_, last_ in [(first.replace(zero, wrong), last), (first, last.replace(zero, wrong)),
                              (first, last[len('(add '):-len(f' {zero})')]), (f'(add {first} {zero})', last),
                              (first.replace('(u32 4)', '(u32 3)', 1), last), (first.replace('(u32 1)', '(u32 2)'), last)]:
            check(halves(first_, last_), False)
        for fields in [('0:1', '4:2', '2:1', '0:0', '1:1'), ('3:1', '4:2', '2:1', '0:0', '1:1'), ('1:0', '4:2', '2:1', '0:0', '1:1'),
                       ('1:1', '3:2', '2:1', '0:0', '1:1'), ('1:1', '4:2', '1:1', '0:0', '1:1'), ('1:1', '4:2', '2:1', '0:0', '0:0')]:
            check(halves(fields=fields), False)

# Sums of f32 along the axis with 5 of 2x5x3 elements: a stage puts term 0 of all six
# sums before term 1, and each pass adds neighbours of all of them.
form, source = '2x5x3;2;0:0,3:0:0,6:1:1', '(program (x) (sum (1) (sub (var x) (var x))))'
terms = f'(div {i} (u32 6))'
place = f'(add (add (mul (div (rem {i} (u32 6)) (u32 3)) (u32 15)) (rem (rem {i} (u32 6)) (u32 3))) (mul {terms} (u32 3)))'
body = f'(sub (load x0 {place}) (load x0 {place}))'
steps = [('3:2', 1, 5, 30, 0, 30, body)] + [
    ('1:2', slot, n, guard, slot % 2 + 1, 6*n, pair(n, 6, 'f32')) for slot, n, guard in [(2, 5, 18), (1, 3, 12), (2, 2, 6)]]


def tall(gpu, steps=steps, shape='2x3', source=source, element='f32'):
    return plan(form, steps[-1][1], shape, [
        (f'{node}:{gpu}:{slot}:{n}:{guard}:0:{(guard+31)//32 if gpu else guard}:{read if k else 0}:{k}',
         kernel([length], guard, body, element=element) if gpu else f'host {element} {guard} {body}')
        for k, (node, slot, n, guard, read, length, body) in enumerate(steps)], source, element)


for gpu in [0, 1]:
    check(tall(gpu))
    check(tall(gpu, shape='2x5'), False)
    check(tall(gpu, source=source.replace('(1)', '(0)')), False)
    for k, field, value in [(0, 0, '0:2'), (0, 0, '1:2'), (0, 0, '3:1'), (0, 2, 6), (0, 3, 24), (1, 0, '3:2'), (1, 2, 6), (1, 3, 12),
                            (1, 6, pair(5, 6, 'f32').replace('(u32 30)', '(u32 32)', 1)), (1, 6, pair(5, 5, 'f32')),
                            (3, 2, 1), (3, 6, pair(3, 6, 'f32').replace('(u32 18)', '(u32 12)')),
                            (0, 6, body.replace('(u32 15)', '(u32 5)')), (0, 6, body.replace('sub', 'add'))]:
        changed = [list(step) for step in steps]
        changed[k][field] = value
        check(tall(gpu, changed), False)
# The first axis already has this order, so its passes can read the operand. No other can.
check(plan('2x3;1;0:0,6:0:0', 1, '3', [('1:1:0:1:2:3:0:3:0:0', f'host f32 3 {pair(2, 3, "f32")}')], element='f32'))
check(plan('2x3;1;0:0,6:0:1', 2, '2', [('1:1:0:1:3:4:0:4:0:0', f'host f32 4 {pair(3, 2, "f32")}'),
                                      ('1:1:0:2:2:2:0:2:1:1', f'host f32 2 {pair(2, 2, "f32")}')], element='f32'), False)
# No terms give zero, and no sums need no thread.
check(plan('0;1;0:0,6:0', 1, 's', [('1:1:0:1:0:1:0:1:0:0', f'host f32 1 {pair(0, 1, "f32")}')], element='f32'))
check(plan('2x0;1;0:0,6:0:0', 1, '0', [('1:1:0:1:2:0:0:0:0:0', f'host f32 0 {pair(2, 0, "f32")}')], element='f32'))

# x w + b: a thread for each element of the product adds the products along a row of
# x and a column of w, from the first to the last.
form = '2x3,3x4,4;4;0:0,0:1,0:2,5:0:1,2:3:2'
source = '(program (x w b) (add (matmul (var x) (var w)) (var b)))'
at_row, at_column = f'(add (mul (div {i} (u32 4)) (u32 3)) term)', f'(add (rem {i} (u32 4)) (mul term (u32 4)))'
body = f'(mul (load x0 {at_row}) (load x1 {at_column}))'
bias = f'(add {load()} (load x1 (rem {i} (u32 4))))'
layers = [plan(form, 4, '2x4', [('2:3:0:3:3:8:0:8:0:0:1:0', f'host f32 8 sum 3 {body}'),
                                ('0:4:0:4:8:8:0:8:3:1:2:0', f'host f32 8 {bias}')], source, 'f32'),
          plan(form, 4, '2x4', [('2:3:1:3:3:8:0:1:0:0:1:0', kernel([6, 12], 8, body, 3, 'f32')),
                                ('0:4:1:4:8:8:0:1:3:1:2:0', kernel([8, 4], 8, bias, element='f32'))], source, 'f32')]
for args in layers:
    check(args)
    for index, old, new in [
            (1, 'matmul', 'mul'), (1, '(var x) (var w)', '(var w) (var x)'), (1, '(matmul (var x) (var w))', '(matmul (var x))'),
            (1, '(var w))', '(var w) (var b))'), (1, '(var b)', '(var x)'), (1, '(var x)', '(transpose (var x))'),
            (2, 'f32;', 'i32;'), (2, '5:0:1', '4:0:1'), (2, '5:0:1', '5:1:0'), (2, '5:0:1', '5:0'), (2, '5:0:1', '5:0:1:0'),
            (2, '5:0:1', '7:0:1'), (2, '3x4', '4x3'), (2, '3x4', '3x4x1'), (2, '2x3', '3'), (2, '2x3', '3x2'), (4, '2x4', '4x2'),
            (4, '2x4', '8'), (5, '2:3:', '0:3:'), (5, '2:3:', '1:3:'), (5, '2:3:', '2:4:'), (5, ':3:3:8:', ':3:2:8:'),
            (5, ':3:3:8:', ':3:4:8:'), (5, ':3:3:8:', ':3:3:7:'), (5, '0:0:1:0', '1:0:0:0'), (6, '3:1:2:0', '2:0:3:1'),
            (7, 'load x0', 'load x1'), (7, 'load x1', 'load x0'), (7, '(mul (load', '(add (load'), (7, 'term)', '(u32 0))'),
            (7, 'div', 'rem'), (7, 'rem', 'div'), (7, '(u32 3)) term', '(u32 4)) term'), (7, '(mul term (u32 4))', '(mul term (u32 3))'),
            (7, body, f'(mul (load x1 {at_column}) (load x0 {at_row}))'), (8, 'rem', 'div'), (8, '(add (load', '(sub (load')]:
        mutate(args, index, old, new)
for index, old, new in [
        (7, f'(var total0 {hidden(0)})', f'(var total0 {hidden(2**31)})'), (7, f'(var total0 {hidden(0)})', '(var total0 (i32 0))'),
        (7, f'(add total0 {hidden(0)})', 'total0'), (7, f'(add total0 {hidden(0)})', f'(add total0 {hidden(2**31)})'),
        (7, '(for term (u32 0)', '(for term (u32 1)'), (7, '(set total0 (add total0', '(set total0 (sub total0'),
        (9, 'float v0 = as_type<float>((0u', 'float v0 = as_type<float>((2147483648u'), (9, 'v0 = (v0 + (', 'v0 = fma('),
        (9, '] = (v0 + as_type<float>((0u + (group_count.y - 1u))))', '] = v0'), (9, 'uint v1 = 0u', 'uint v1 = 1u'), (9, 'v1 < v1_end', 'v1 <= v1_end'),
        (9, 'FP_CONTRACT OFF', 'FP_CONTRACT ON'), (9, ' * a1', ' + a1'), (9, 'v0 = (v0 + (', 'v0 = ((')]:
    mutate(layers[1], index, old, new)
# The product of f16 operands: to_f32 (matmul (to_f16 x) (to_f16 w)). Its loop adds f32 numbers, and
# only the sum is an f16 number.
form = '2x3,3x4;5;0:0,0:1,27:0:2,27:1:2,5:2:3:2,27:4:1'
source = '(program (x w) (cast f32 (matmul (cast f16 (var x)) (cast f16 (var w)))))'
wide = body.replace('(load x0', '(convert f32 (load x0').replace('(load x1', '(convert f32 (load x1').replace(
    at_row + ')', at_row + '))').replace(at_column + ')', at_column + '))')
to_half, to_full = f'(convert f16 {load()})', f'(convert f32 {load()})'
halves = []
for gpu in [0, 1]:
    texts = ([kernel([6], 6, to_half, element='f32', output='f16'), kernel([12], 12, to_half, element='f32', output='f16'),
              kernel([6, 12], 8, wide, 3, 'f32', types=['f16', 'f16'], output='f16'), kernel([8], 8, to_full, element='f32', types=['f16'])] if gpu else
             [f'host f16 6 {to_half}', f'host f16 12 {to_half}', f'host f16 8 sum 3 {wide}', f'host f32 8 {to_full}'])
    groups = (lambda n: 1) if gpu else (lambda n: n)
    halves.append(plan(form, 5, '2x4', [
        (f'0:2:{gpu}:2:6:6:0:{groups(6)}:0:0', texts[0]), (f'0:3:{gpu}:3:12:12:0:{groups(12)}:1:0', texts[1]),
        (f'2:4:{gpu}:4:3:8:0:{groups(8)}:2:1:3:2', texts[2]), (f'0:5:{gpu}:5:8:8:0:{groups(8)}:4:3', texts[3])], source, 'f32'))
    check(halves[gpu])
    for index, old, new in [
            (1, '(cast f16 (var x))', '(var x)'), (1, '(cast f32 (matmul (cast f16 (var x)) (cast f16 (var w))))', '(matmul (var x) (var w))'),
            (1, '(matmul (cast f16 (var x)) (cast f16 (var w)))', '(cast f16 (matmul (var x) (var w)))'), (1, 'matmul', 'mul'),
            (2, '5:2:3:2', '5:2:3'), (2, '5:2:3:2', '5:2:3:1'), (2, '5:2:3:2', '5:2:3:0'), (2, '5:2:3:2', '5:2:3:02'), (2, '5:2:3:2', '5:3:2:2'),
            (2, '5:2:3:2', '5:2:1:2'), (2, '5:2:3:2', '5:0:1:2'), (2, '5:2:3:2', '5:0:3:2'), (2, '5:2:3:2', '5:0:1'), (2, '5:2:3:2', '4:2:3:2'),
            (2, 'f32;', 'i32;'), (11, 'f16', 'f32'), (11, '(convert f32 (load x0', '((load x0'), (11, 'convert f32', 'convert f16'),
            (11, wide, body), (11, wide, f'(convert f32 (convert f16 {wide}))'), (11, 'load x1', 'load x0')]:
        mutate(halves[gpu], index, old, new)
assert 'float v0 = as_type<float>' in halves[1][15] and '] = k_to_half((v0 + as_type<float>' in halves[1][15]
for index, old, new in [
        (11, f'(convert f16 (add total0 {hidden(0)}))', f'(add total0 {hidden(0)})'), (11, f'(convert f16 (add total0 {hidden(0)}))', '(convert f16 total0)'),
        (11, '(set total0 (add total0', '(set total0 (add (convert f32 (convert f16 total0))'), (11, '(input x1 f16)', '(input x1 f32)'),
        (11, '(output y f16)', '(output y f32)'), (15, 'float v0', 'half v0'), (15, 'k_to_half((v0', 'half((v0'), (15, 'k_to_half((v0', '((v0'),
        (15, 'v0 = (v0 + (', 'v0 = float(k_to_half(v0 + ('), (15, '(float(a0', '((a0'), (15, 'half *a1', 'float *a1'), (15, 'half *a2', 'float *a2')]:
    mutate(halves[1], index, old, new)
# No result is an f16 number. The stage of the product can also compute its f16 operands.
inside = f'(mul (convert f32 (convert f16 (load x0 {at_row}))) (convert f32 (convert f16 (load x1 {at_column}))))'
for rest, root, last, accept in [('', 4, [], False), (',27:4:1', 5, [('0:5:0:3:8:8:0:8:2:1', f'host f32 8 {to_full}')], True)]:
    stages = [('2:4:0:2:3:8:0:8:0:0:1:0', f'host f16 8 sum 3 {inside}'), *last]
    check(plan(f'2x3,3x4;{root};0:0,0:1,27:0:2,27:1:2,5:2:3:2{rest}', 3 if last else 2, '2x4', stages, element='f32'), accept)
# An operand can be computed in the same stage, but not the product in that of its user.
form = '2x2,2x2;3;0:0,0:1,2:0:0,5:2:1'
at_row, at_column = f'(add (mul (div {i} (u32 2)) (u32 2)) term)', f'(add (rem {i} (u32 2)) (mul term (u32 2)))'
twice = f'(mul (add (load x0 {at_row}) (load x0 {at_row})) (load x1 {at_column}))'
check(plan(form, 2, '2x2', [('2:3:0:2:2:4:0:4:0:0:1:0', f'host f32 4 sum 2 {twice}')], element='f32'))
for other in [twice.replace('(add (load', '(mul (load', 1), twice.replace(at_row, at_column, 1)]:
    check(plan(form, 2, '2x2', [('2:3:0:2:2:4:0:4:0:0:1:0', f'host f32 4 sum 2 {other}')], element='f32'), False)
body = f'(mul (load x0 {at_row}) (load x1 {at_column}))'
for node, accept in [('5:0:1', True), ('5:1:0', False), ('4:0:1', False)]:
    check(plan(f'2x2,2x2;2;0:0,0:1,{node}', 2, '2x2', [('2:2:0:2:2:4:0:4:0:0:1:0', f'host f32 4 sum 2 {body}')], element='f32'), accept)
check(plan('2x2,2x2;3;0:0,0:1,5:0:1,2:2:2', 2, '2x2',
           [('2:3:0:2:2:4:0:4:0:0:1:0', f'host f32 4 sum 2 (add {body} {body})')], element='f32'), False)
# Extents of zero and one. A product without terms has zeros. The number of terms is signed in Metal.
for shapes, shape, terms, guard, left, right, accept in [
        ('1x3,3x1', '1x1', 3, 1, 'term', 'term', True), ('2x1,1x3', '2x3', 1, 6, f'(add (div {i} (u32 3)) term)',
                                                          f'(add (rem {i} (u32 3)) (mul term (u32 3)))', True),
        ('2x0,0x3', '2x3', 0, 6, 'term', f'(add (rem {i} (u32 3)) (mul term (u32 3)))', True),
        ('0x3,3x2', '0x2', 3, 0, 'term', '(mul term (u32 2))', True), ('2x3,3x0', '2x0', 3, 0, '(add (mul (u32 0) (u32 3)) term)', '(mul term (u32 0))', True),
        (f'1x{2**31-1},{2**31-1}x1', '1x1', 2**31-1, 1, 'term', 'term', True),
        (f'1x{2**31},{2**31}x1', '1x1', 2**31, 1, 'term', 'term', False),
        (f'1x{2**16},{2**16}x{2**16}', f'1x{2**16}', 2**16, 2**16, 'term', f'(add {i} (mul term (u32 {2**16})))', True),
        (f'1x{2**16+1},{2**16+1}x{2**16}', f'1x{2**16}', 2**16+1, 2**16, 'term', f'(add {i} (mul term (u32 {2**16})))', False)]:
    size = [eval(text.replace('x', '*')) for text in shapes.split(',')]
    for gpu in [0, 1]:
        body = f'(mul (load x0 {left}) (load x1 {right}))'
        text = kernel(size, guard, body, terms, 'f32') if gpu else f'host f32 {guard} sum {terms} {body}'
        check(plan(f'{shapes};2;0:0,0:1,5:0:1', 2, shape,
                   [(f'2:2:{gpu}:2:{terms}:{guard}:0:{(guard+31)//32 if gpu else guard}:0:0:1:0', text)], element='f32'), accept)

# A product in tiles. Each thread has 4 rows of 2 elements, or fewer at the edge, and a
# group of 32 threads has 16 rows of 16. The planner uses this for large results only.
def product(m, k, n, columns=None, half=False):
    columns = n if columns is None else columns
    def left(row):  # what term reads of x, whose rows have k numbers
        return 'term' if m == 1 or k == 0 else f'(add {row} term)' if k == 1 else f'(add (mul {row} (u32 {k})) term)'

    def right(column):
        return 'term' if n == 1 else f'(add {column} (mul term (u32 {n})))'

    def times(x, y):
        x, y = f'(load x0 {x})', f'(load x1 {y})'
        return f'(mul (convert f32 {x}) (convert f32 {y}))' if half else f'(mul {x} {y})'
    if columns:
        def body(row, column):
            element = f'(add (mul {row} (u32 {n})) {column})'
            return times(left(row if n > 1 else element), right(column if m > 1 else element))
        groups = tiles(m*n // columns) * tiles(columns)
    else:
        body = times(left(f'(div {i} (u32 {n}))'), right(f'(rem {i} (u32 {n}))'))
        groups = (m*n + 31) // 32
    if half:  # between conversions on the host
        text = kernel([m*k, k*n], m*n, body, k, 'f32', columns, ['f16', 'f16'], 'f16')
        return plan(f'{m}x{k},{k}x{n};5;0:0,0:1,27:0:2,27:1:2,5:2:3:2,27:4:1', 5, f'{m}x{n}',
                    [(f'0:2:0:2:{m*k}:{m*k}:0:{m*k}:0:0', f'host f16 {m*k} (convert f16 {load()})'),
                     (f'0:3:0:3:{k*n}:{k*n}:0:{k*n}:1:0', f'host f16 {k*n} (convert f16 {load()})'),
                     (f'2:4:1:4:{k}:{m*n}:{columns}:{groups}:2:1:3:2', text),
                     (f'0:5:0:5:{m*n}:{m*n}:0:{m*n}:4:3', f'host f32 {m*n} (convert f32 {load()})')],
                    '(program (x w) (cast f32 (matmul (cast f16 (var x)) (cast f16 (var w)))))', 'f32')
    return plan(f'{m}x{k},{k}x{n};2;0:0,0:1,5:0:1', 2, f'{m}x{n}',
                [(f'2:2:1:2:{k}:{m*n}:{columns}:{groups}:0:0:1:0', kernel([m*k, k*n], m*n, body, k, 'f32', columns))],
                '(program (x w) (matmul (var x) (var w)))', 'f32')


for size in [(16, 2, 16), (17, 3, 33), (5, 1, 3), (64, 64, 64), (1, 2, 40), (40, 2, 1), (3, 0, 20)]:
    check(product(*size))
check(product(17, 3, 33, columns=0))
for size in [(16, 2, 16), (17, 3, 33), (5, 1, 3), (1, 2, 40), (40, 2, 1), (3, 0, 20)]:
    check(product(*size, half=True))
check(product(17, 3, 33, columns=0, half=True))
check(product(4, 3, 32, columns=64, half=True), False)
tiled = product(17, 3, 33, half=True)
for index, old, new in [(11, f'(convert f16 (add total{k} {hidden(0)}))', new) for k in [0, 5, 7]
                        for new in [f'(add total{k} {hidden(0)})', f'(convert f16 (add total{k ^ 1} {hidden(0)}))']] + [
        (11, '(input x0 f16)', '(input x0 f32)'), (15, 'float v4', 'half v4'), (15, 'k_to_half((v5', 'half((v5'), (15, 'k_to_half((v5', 'k_to_half((v4')]:
    mutate(tiled, index, old, new)
# Another number of columns with a product as large. The indices do not follow.
check(product(16, 3, 32, columns=16), False)
check(product(4, 3, 32, columns=64), False)
# The indices past the edge are 32-bit words too, and so are the threads.
check(product(2**16-1, 1, 2**16-1))
check(product(2**16+1, 1, 2**16-2), False)
check(product(2**16+1, 1, 2**16-2, columns=0))
check(product(1, 1, 2**32-1), False)

# Any sum along an axis can have its result in tiles, here that of 3 matrices of i32.
def layers_in_tiles(m, n, columns):
    def body(row, column):
        return f'(load x0 (add (add (mul {row} (u32 {columns})) {column}) (mul term (u32 {m*n}))))'
    return plan(f'3x{m}x{n};1;0:0,6:0:0', 1, f'{m}x{n}',
                [(f'2:1:1:1:3:{m*n}:{columns}:{tiles(m*n // columns) * tiles(columns)}:0:0',
                  kernel([3*m*n], m*n, body, 3, columns=columns))], '(program (x) (sum (0) (var x)))')


for columns, accept in [(20, True), (10, True), (1, True), (200, True), (40, True), (19, False), (201, False), (400, False)]:
    check(layers_in_tiles(10, 20, columns), accept)

tiled = product(17, 3, 33)
row, column = [f'(add (add (mul ({a} (u32 16)) (mul ({b}) (u32 {c}))) (u32 0))' for a, b, c in [
    (f'div {i} (u32 96))', f'div (rem {i} (u32 32)) (u32 8)', 4), (f'rem (div {i} (u32 32)) (u32 3))', f'rem {i} (u32 8)', 2)]]
assert f'(if (and (lt {row} (u32 17)) (lt {column} (u32 33))) (then\n' in tiled[6]
for index, old, new in [
        (5, ':561:33:6:', ':561:0:6:'), (5, ':561:33:6:', ':561:17:6:'), (5, ':561:33:6:', ':561:33:5:'),
        (5, ':561:33:6:', ':561:33:7:'), (5, ':561:33:6:', ':560:33:6:'), (5, ':561:33:6:', ':561:32:6:'),
        (5, '2:2:1:', '2:2:0:'), (5, '2:2:1:', '1:2:1:'), (5, ':3:561:', ':2:561:'),
        (6, '(u32 192)) (then', '(u32 561)) (then'), (6, '(u32 192)) (then', '(u32 191)) (then'),
        (6, f'(if (and (lt {row} (u32 17)) (lt {column} (u32 33)))', f'(if (lt {row} (u32 17))'),
        (6, f'(if (and (lt {row} (u32 17)) (lt {column} (u32 33)))', f'(if (lt {column} (u32 33))'),
        (6, f'(lt {row} (u32 17))', f'(le {row} (u32 17))'), (6, f'(lt {row} (u32 17))', f'(lt {row} (u32 32))'),
        (6, f'(rem {row} (u32 17))', row), (6, f'(rem {column} (u32 33))', column), (6, f'(rem {row} (u32 17))', f'(rem {row} (u32 16))'),
        (6, '(set total1 (add total1', '(set total1 (add total0'), (6, '(set total1', '(set total2'), (6, '(add total7', '(add total6'),
        (6, '(store y (add (mul', '(store y (add (div'), (6, '(var total7', '(var total8'), (6, ') (u32 1))', ') (u32 0))'),
        (7, ' && ', ' || '), (7, ' < 17u', ' <= 17u'), (7, ' < 33u', ' < 34u'), (7, 'global_id.x < 192u', 'global_id.x < 193u'),
        (7, 'uint v8 = 0u', 'uint v8 = 1u'), (7, 'v8_end = 3u', 'v8_end = 4u'), (7, 'v3 = (v3 + ', 'v3 = (v2 + '),
        (7, '] = (v5 + ', '] = (v4 + '), (7, 'float v4', 'float v9'), (7, 'k_rem(global_id.x, 8u)', 'k_rem(global_id.x, 7u)')]:
    mutate(tiled, index, old, new)
check(tiled[:6] + product(17, 3, 33, columns=0)[6:], False)

# Each slot has its own block of memory. The blocks can come in any order.
def memory(slots, room=4096):
    return ''.join(f'm:{slot}:{slot*room}:{room}:0,' for slot in range(slots))


# Every argument has one spelling. Numbers have no leading zeros or separators, and
# a program has single spaces.
canonical = plan(graph, 2, 's', stages, total)
for index, old, new in [(1, ' ', '  '), (1, '(int 7)', '(int 07)'), (1, '(int 7)', '(int +7)'), (1, '(int 7)', '( int 7)'),
                        (1, '(program', ' (program'), (2, '1:7', '1:07'), (2, '3;5', '03;5'), (2, '0:0,', '0:00,'),
                        (3, '2', '02'), (5, '0:', '00:'), (5, ':3', ':03'), (0, 'scone16', 'scone10'),
                        (2, 'i32;', 'i32; '), (2, 'i32;', 'I32;')]:
    mutate(canonical, index, old, new)

# Device tickets are global. Unrelated submissions can occur between 4 and 9.
events = (memory(3) + 'w:0:12,r:0:12:0,w:1:12,r:1:12:0,w:2:12,g:4:1:1:1:1:32:1:1:2:0,g:9:2:1:1:1:32:1:1:1:4,'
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
for old, new in [
    ('m:1:4096:4096:0,', ''),                     # a slot without memory
    ('m:1:4096:4096:0,', 'm:1:4096:4096:0,m:1:12288:4096:0,'),  # or with two
    ('m:1:4096:4096:0,', 'm:1:4096:4096:0,' * 2),
    ('m:1:4096', 'm:1:0'), ('m:1:4096', 'm:1:4092'), ('m:0:0', 'm:0:4'), ('m:2:8192', 'm:2:8188'),
    ('m:1:4096:4096', 'm:1:4096:4100'), ('m:0:0:4096', 'm:0:0:12288'),   # overlaps
    ('m:1:4096:4096', 'm:1:4096:8'), ('m:2:8192:4096', 'm:2:8192:3'), ('m:0:0:4096', 'm:0:0:11'),
    ('m:2:8192:', 'm:2:8193:'), ('m:1:4096:4096:0', 'm:1:4096:4096:3'),
    ('m:1:4096:4096:0', 'm:1:4096:4096'), ('m:1:4096:4096:0', 'm:3:4096:4096:0'),
    (',s,', ',s,m:3:12288:4096:0,'), (',d:0', ',d:0,m:3:12288:4096:0'),
]:
    mutate(run, 1, old, new)
# The runtime takes memory just before the first use, and in the order of use.
first = events.replace(memory(3), '')
for before, block in [('w:0:12', 'm:0:8192:12:0'), ('w:1:12', 'm:1:0:8192:0'), ('w:2:12', 'm:2:8204:4096:0')]:
    first = first.replace(before, block + ',' + before)
check(['queue', first] + good)
for block, use in [('m:0:8192:12:0', 'w:0:12'), ('m:1:0:8192:0', 'w:1:12'), ('m:2:8204:4096:0', 'w:2:12')]:
    mutate(['queue', first] + good, 1, block + ',' + use, use + ',' + block)
for old, new in [('w:0:12', 'w:00:12'), ('w:0:12', 'w:0:012'), ('c:4', 'c:04'), (',s,', ',s:,')]:
    mutate(run, 1, old, new)
# The same total thread count with a different shape is not the same grid.
for shape in ['', ':2:1:1:16:1:1', ':1:1:1:16:2:1', ':1:1:1:16:1:2',
              ':1:2:1:32:1:1', ':1:1:2:32:1:1', ':0:1:1:32:1:1']:
    mutate(run, 1, ':1:1:1:32:1:1', shape)
for ticket in ['3', '4']:  # coordinated ticket and receipt changes
    check(['queue', events.replace(':9', ':' + ticket).replace('c:9', 'c:' + ticket)
           .replace('g:9', 'g:' + ticket)] + good, False)
mutate(run, -1-len(good[5:])//3, 'load x0', 'load y')
mutate(run, -1, '? a0', '? a1')
check(['queue', 's,' * 2048 + 's'] + good, False)
# Every source has its own producer.
events = (memory(6) + 'w:0:8,w:1:8,w:2:4,g:1:3:1:1:1:32:1:1:0:0:1:0,g:2:4:1:1:1:32:1:1:0:0,'
          'g:3:5:1:1:1:32:1:1:3:1:4:2:2:0,c:1,c:2,c:3,r:5:8:3,s,d:0,d:1,d:2,d:3,d:4,d:5')
run = ['queue', events] + several
check(run)
for old, new in [('3:1:4:2:2:0', '3:2:4:1:2:0'), ('3:1:4:2:2:0', '4:2:3:1:2:0'), ('3:1:4:2:2:0', '3:1:4:2'),
                 ('w:1:8,w:2:4', 'w:2:4,w:1:8'), ('w:2:4', 'w:2:8'), ('w:2:4,', '')]:
    mutate(run, 1, old, new)

# The host goes on while the device works. The device computes x * y and x + y, and the host s - 1. Then the
# host adds 1 to x * y. It waits only for what it uses, and for all work before it reads the results.
beside = plan('3,3,3;4,6,8;0:0,0:1,0:2,4:0:1,2:0:1,1:4294967295,2:2:5,1:1,2:3:7', '4,5,6', '3,3,3', [
    ('0:3:1:3:3:3:0:1:0:0:1:0', kernel([3, 3], 3, f'(mul {load()} {load(1)})')),
    ('0:4:1:4:3:3:0:1:0:0:1:0', kernel([3, 3], 3, f'(add {load()} {load(1)})')),
    ('0:6:0:5:3:3:0:3:2:0', f'host i32 3 (add {load()} (i32 -1))'),
    ('0:8:0:6:3:3:0:3:3:1', f'host i32 3 (add {load()} (i32 1))')])
events = (memory(7) + 'w:0:12,w:1:12,w:2:12,g:4:3:1:1:1:32:1:1:0:0:1:0,g:8:4:1:1:1:32:1:1:0:0:1:0,'
          'r:2:12:0,w:5:12,c:4,r:3:12:4,w:6:12,c:8,r:4:12:8,r:5:12:0,r:6:12:0,s,' + ','.join(f'd:{k}' for k in range(7)))
run = ['queue', events] + beside
check(run)
for old, new in [  # it can also wait longer, as in version 1.4
        ('r:2:12:0,w:5:12,c:4,', 'c:4,r:2:12:0,w:5:12,'), ('r:2:12:0,w:5:12,c:4,', 'r:2:12:0,c:4,w:5:12,'),
        ('r:3:12:4,w:6:12,c:8,', 'c:8,r:3:12:4,w:6:12,'), ('r:3:12:4,w:6:12,c:8,', 'r:3:12:4,c:8,w:6:12,')]:
    assert old in events
    check(['queue', events.replace(old, new)] + beside)
for old, new in [
        ('c:4,', ''), ('c:8,', ''), ('c:4,r:3:12:4', 'r:3:12:4,c:4'), ('c:8,r:4:12:8', 'r:4:12:8,c:8'),
        ('c:4', 'c:8'), ('c:4,r:3:12:4,w:6:12,c:8', 'c:8,r:3:12:4,w:6:12,c:4'), ('c:8', 'c:4'), ('c:8', 'c:8,c:8'),
        ('r:3:12:4', 'r:3:12:8'), ('r:3:12:4', 'r:3:12:0'), ('r:4:12:8', 'r:4:12:4'), ('r:2:12:0', 'r:2:12:4'),
        ('c:8,r:4:12:8,r:5:12:0,r:6:12:0', 'r:5:12:0,c:8,r:4:12:8,r:6:12:0'), ('g:8', 'g:4'), ('g:8', 'g:3'),
        ('r:2:12:0,w:5:12', 'w:5:12,r:2:12:0'), ('w:5:12', 'w:3:12'), ('w:5:12', 'w:0:12'),
        ('c:4', 'd:2,c:4'), ('s,d:0', 'd:0,s')]:
    mutate(run, 1, old, new)
# The stages x + 1 on the host, its product with y on the device, and y + 1 on the host, in the slot of x + 1. The
# device must have read that slot before.
reused = plan('3,3;4,5;0:0,0:1,1:1,2:0:2,4:3:1,2:1:2', '3,2', '3,3', [
    ('0:3:0:2:3:3:0:3:0:0', f'host i32 3 (add {load()} (i32 1))'),
    ('0:4:1:3:3:3:0:1:2:1:1:0', kernel([3, 3], 3, f'(mul {load()} {load(1)})')),
    ('0:5:0:2:3:3:0:3:1:0', f'host i32 3 (add {load()} (i32 1))')])
events = (memory(4) + 'w:0:12,w:1:12,r:0:12:0,w:2:12,g:4:3:1:1:1:32:1:1:2:0:1:0,r:1:12:0,c:4,w:2:12,'
          'r:3:12:4,r:2:12:0,s,d:0,d:1,d:2,d:3')
run = ['queue', events] + reused
check(run)
check(['queue', events.replace('r:1:12:0,c:4,', 'c:4,r:1:12:0,')] + reused)
for old, new in [('c:4,w:2:12', 'w:2:12,c:4'), ('c:4,', ''), ('r:1:12:0,c:4,w:2:12,r:3:12:4', 'r:1:12:0,w:2:12,r:3:12:4,c:4')]:
    mutate(run, 1, old, new)

# The longest plan with the most slots: x + 1 + ... + 1. The check of a long trace
# must not take long (see the time limit in check).
length = 128
nodes = ['0:0', '1:1'] + [f'2:{k+1 if k else 0}:1' for k in range(length)]
stages, trace, writers = [], 'w:0:12,', {0: 0}
for k in range(length):
    source, slot = (k-1) % 64 + 1 if k else 0, k % 64 + 1
    stages.append((f'0:{k+2}:0:{slot}:3:3:0:3:{source}:{k}', f'host i32 3 (add {load()} (i32 1))'))
    trace += f'r:{source}:12:0,w:{slot}:12,'
slots = 65
long = plan(f'3;{length+1};' + ','.join(nodes), (length-1) % 64 + 1, '3', stages)
trace = memory(slots) + trace + f'r:{(length-1) % 64 + 1}:12:0,s,' + ','.join(f'd:{i}' for i in range(slots))
check(long)
check(['queue', trace] + long)
mutate(['queue', trace] + long, 1, 'm:64:262144:', 'm:64:258048:')

# Steps whose state stays on the device: x + y and then twice that sum, on the device. The
# second result is the input y of the next step. Other work has the tickets between them.
doubled = plan('3,3;2,3;0:0,0:1,2:0:1,2:2:2', '2,3', '3,3', [
    ('0:2:1:2:3:3:0:1:0:0:1:0', kernel([3, 3], 3, f'(add {load()} {load(1)})')),
    ('0:3:1:3:3:3:0:1:2:1', kernel([3], 3, f'(add {load()} {load()})'))])


def step(ticket, before, after, blocks='m:0:0:12:0,m:2:16:12:0,m:3:32:12:0,'):
    given = f'm:1:48:12:0,t:1:{before},' if before else 'm:1:48:12:0,'
    return (given + blocks + 'w:0:12,' + ('' if before else 'w:1:12,') +
            f'g:{ticket}:2:1:1:1:32:1:1:0:0:1:0,g:{ticket+1}:3:1:1:1:32:1:1:2:{ticket},'
            f'c:{ticket},c:{ticket+1},r:2:12:{ticket},s,k:3:{after},' + (f'k:1:{before},' if before else '') +
            'd:0,' + ('' if before else 'd:1,') + 'd:2')


def sequence(before, *runs):
    return ['steps', '1', '1', before, str(len(runs))] + list(runs) + doubled


three = step(4, None, 7), step(9, 7, 8), step(20, 8, 12)
check(sequence('', *three))
for k, run in enumerate(three):
    check(sequence('' if k == 0 else ['7', '8'][k-1], run))
    check(sequence('6', run), False)
# A step that is missing, done twice, or done before another one.
for runs in [(0, 2), (0, 0), (0, 1, 1), (0, 1, 2, 2), (1,), (1, 0), (0, 2, 1)]:
    check(sequence('', *[three[k] for k in runs]), False)
check(sequence('7', *three[1:]))
check(sequence('', three[0], step(9, 7, 8), step(20, 7, 12)), False)  # from the state before the last
late = sequence('7', three[1])
for index, old, new in [
        (1, '1', '0'), (2, '1', '0'), (1, '1', '1,1'), (3, '7', '07'), (4, '1', '2'), (4, '1', '0'),
        (5, 't:1:7', 't:0:7'), (5, 't:1:7', 't:1:8'), (5, 't:1:7,', ''), (5, 't:1:7,', 't:1:7,t:1:7,'),
        (5, 't:1:7', 'w:1:12'), (5, 't:1:7', 't:1:7:0'), (5, 'm:1:48:12:0,t:1:7', 't:1:7,m:1:48:12:0'),
        (5, 'm:1:48:12:0', 'm:1:48:12:8'), (5, 'm:1:48', 'm:1:40'), (5, 'm:1:48:12', 'm:1:48:8'),
        (5, '0:0:1:0', '0:0:1:8'), (5, 'g:9:2', 'g:9:1'), (5, 's,', 'r:3:12:10,s,'), (5, 's,', 'r:1:12:0,s,'),
        (5, 's,k:3:8', 'k:3:8,s'), (5, 'k:3:8,k:1:7', 'k:1:7,k:3:8'), (5, 'k:1:7', 'k:1:9'), (5, 'k:1:7', 'd:1'),
        (5, 'k:3:8,', ''), (5, 'k:3:8', 'd:3'), (5, 'd:0', 'k:0:9'), (5, 'd:0,d:2', 'd:2,d:0'), (5, 'c:10,', ''),
        (5, 'k:3:8', 'k:2:8')]:
    mutate(late, index, old, new)
check(['queue', three[0]] + doubled, False)
check(['queue', three[1]] + doubled, False)

# Large grids remain symbolic. The largest aligned grid fits u32, one more
# active lane makes the rounded-up dispatch overflow. Empty maps have no
# submission, including on GPU.
for n, gpu in [(0, True), (0, False), (33, True), (2**32-32, True), (2**32-31, True),
               (2**32-1, True), (2**32-1, False), (2**32, False)]:
    groups = (n+31)//32 if gpu else n
    expr = f'(add (mul {load() if n else "(load x0 (u32 0))"} (i32 0)) (i32 0))'
    body = kernel([n], n, expr) if gpu else f'host i32 {n} {expr}'
    one = plan(f'{n};4;0:0,1:0,4:0:1,1:0,2:2:3', 1, str(n), [(f'0:4:{int(gpu)}:1:{n}:{n}:0:{groups}:0:0', body)])
    fits = groups * (32 if gpu else 1) < 2**32
    check(one, fits)
    work = (f'g:5:1:{groups}:1:1:32:1:1:0:0,c:5,r:1:{4*n}:5' if gpu and n else
            f'r:1:{4*n}:0' if gpu else f'r:0:{4*n}:0,w:1:{4*n},r:1:{4*n}:0')
    log = (memory(2, 2**34+4) if n else '') + f'w:0:{4*n},{work},s,d:0,d:1'
    check(['queue', log] + one, fits)
    if gpu and n:
        check(['queue', log.replace(f':{groups}:1:1:32', f':{groups+1}:1:1:32')] + one, False)
        check(['queue', log.replace('g:5:1', 'g:5:0')] + one, False)
# Lengths are 32-bit words in Metal, and so are the indices 2i and 2i+1 of a pass.
for n, fits in [(2**32-65, True), (2**32-1, True), (2**32, False), (2**32+6, False)]:
    stages, length = [], n
    while length > 1:
        guard, gpu, slot = (length+1)//2, not stages, 1 + len(stages) % 2
        text = kernel([length], guard, pair(length)) if gpu else f'host i32 {guard} {pair(length)}'
        stages.append((f'1:1:{int(gpu)}:{slot}:{length}:{guard}:0:{(guard+31)//32 if gpu else guard}:'
                       f'{3-slot if stages else 0}:{len(stages)}', text))
        length = guard
    check(plan(f'{n};1;0:0,6:0', slot, 's', stages), fits)


# The definition of f32 numbers against another one, which computes with fractions. The
# package does not have it.
def value(graph, *inputs):
    """What Lean computes for the bits of the inputs."""
    texts = [''.join(f'{x:08x}' for x in bits) for bits in inputs]
    run = subprocess.run([binary, 'value', graph, *texts], text=True, capture_output=True, timeout=60)
    assert (run.returncode, run.stderr) == (0, '') and run.stdout.startswith('value '), run
    digits = run.stdout[6:-1]
    return [int(digits[k:k+8], 16) for k in range(0, len(digits), 8)]


def order(least, x, y):
    """min or max: -0 is less than 0, and a NaN gives a NaN."""
    x, y = (0 if bits & 0x7fffffff < 0x00800000 else bits & 0x7fffffff for bits in (x, y)), (x >> 31, y >> 31)
    (a, b), (p, q) = x, y
    if max(a, b) > 0x7f800000:
        return 0x7fc00000
    first = (-1-a if p else a) < (-1-b if q else b)
    return a | p << 31 if first == least else b | q << 31


reference = Path(__file__).resolve().parent.parent / 'test/reference/generate_m4.py'
compared = 0
if reference.exists():
    spec = importlib.util.spec_from_file_location('generate_m4', reference)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    operations = {2: lambda x, y: oracle.arithmetic('add', x, y), 3: lambda x, y: oracle.arithmetic('sub', x, y),
                  4: lambda x, y: oracle.arithmetic('mul', x, y),
                  8: lambda x, y: order(True, x, y), 9: lambda x, y: order(False, x, y)}
    # Zeros, the least and largest numbers, powers of two with their neighbours, numbers
    # whose sums and products are ties, too small or too large, infinities and NaNs.
    edges = [0, 1, 2, 0x007fffff, 0x00800000, 0x00800001, 0x00800002, 0x00ffffff, 0x01000000, 0x01000001,
             0x0c000000, 0x1fffffff, 0x20000000, 0x20000001, 0x33000000, 0x33000001, 0x337fffff, 0x33800000,
             0x33800001, 0x34000000, 0x3effffff, 0x3f000000, 0x3f7ffffe, 0x3f7fffff, 0x3f800000, 0x3f800001,
             0x3f800002, 0x3f800003, 0x3fffffff, 0x40000000, 0x40000001, 0x4b000001, 0x4b7fffff, 0x4b800000,
             0x5f7fffff, 0x5f800000, 0x72ffffff, 0x73000000, 0x73000001, 0x7effffff, 0x7f000000, 0x7f000001,
             0x7f7ffffe, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff]
    edges += [bits | 1 << 31 for bits in edges]
    pairs = [(x, y) for x in edges for y in edges]
    number = random.Random(1)
    for _ in range(4000):
        x, y = number.getrandbits(32), number.getrandbits(32)
        # Sums whose rounding depends on the last digits have exponents that are close.
        far = (x >> 23 & 255) + number.randint(-27, 27)
        pairs += [(x, y), (x, y & 0x807fffff | max(0, min(254, far)) << 23),
                  # Products near 2^-126 and near 2^128.
                  (x, y & 0x807fffff | max(0, min(254, number.choice([127, 126, 381, 382]) - (x >> 23 & 255))) << 23),
                  # Few digits, so that sums and products are often ties.
                  (x & 0xfff80000, y & 0x807ff800 | max(0, min(254, far)) << 23)]
    for code, operation in operations.items():
        for start in range(0, len(pairs), 500):
            part = pairs[start:start+500]
            n, (x, y) = len(part), zip(*part)
            answers = value(f'f32;{n},{n};2;0:0,0:1,{code}:0:1', x, y)
            for a, b, answer, expected in zip(x, y, answers, [operation(a, b) for a, b in part]):
                assert answer == expected, f'operation {code} of {a:08x} and {b:08x}: {answer:08x}, not {expected:08x}'
            compared += n
    # Results at every edge, so that a rule that is never used is noticed.
    results = [[operation(x, y) for x, y in pairs] for operation in operations.values()]
    for name, bits in zip(['+', '-', '*'], results):
        kinds = {0, 1 << 31, 0x00800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000}
        assert kinds <= set(bits), (name, kinds - set(bits))


# The conversions between f32 and f16. To f32, every f16 number is compared with what Python
# reads from its bits, as an IEEE number of 16 bits.
def cast(to, numbers):
    """What Lean gives for these bits."""
    (taken, given), answers = ((4, 8) if to == 'f32' else (8, 4)), []
    for start in range(0, len(numbers), 4096):
        text = ''.join(f'{bits:0{taken}x}' for bits in numbers[start:start+4096])
        run = subprocess.run([binary, 'cast', to, text], text=True, capture_output=True, timeout=60)
        assert (run.returncode, run.stderr) == (0, '') and run.stdout.startswith('cast '), run
        digits = run.stdout[5:-1]
        assert len(digits) * taken == len(text) * given, run
        answers += [int(digits[k:k+given], 16) for k in range(0, len(digits), given)]
    return answers


def single(x):
    """The bits of a number of f32. Nothing here needs to be rounded."""
    assert struct.unpack('<f', struct.pack('<f', x))[0] == x
    return struct.unpack('<I', struct.pack('<f', x))[0]


halves = range(1 << 16)
nans = {bits for bits in halves if bits & 0x7fff > 0x7c00}
converted = cast('f32', halves)
for bits, answer in zip(halves, converted):
    expected = 0x7fc00000 if bits in nans else single(struct.unpack('<e', struct.pack('<H', bits))[0])
    assert answer == expected, f'to_f32 of {bits:04x}: {answer:08x}, not {expected:08x}'
# The way back gives the same bits. All NaNs are one.
assert cast('f16', converted) == [0x7e00 if bits in nans else bits for bits in halves]

# To f16, each number halfway between two neighbours goes to the even one, and the f32
# numbers next to it go to the closer one. The last of these is 65520, where infinity begins.
ties = []
for bits in range(0x7c00):
    below = struct.unpack('<e', struct.pack('<H', bits))[0]
    above = struct.unpack('<e', struct.pack('<H', bits+1))[0] if bits < 0x7bff else 65536.0
    middle = single((below + above) / 2)
    ties += [(middle-1, bits), (middle, bits + bits % 2), (middle+1, bits+1)]
assert ties[-3:] == [(0x477fefff, 0x7bff), (0x477ff000, 0x7c00), (0x477ff001, 0x7c00)]
assert ties[:3] == [(0x32ffffff, 0), (0x33000000, 0), (0x33000001, 1)]  # 2^-25
ties += [(0, 0), (1, 0), (0x007fffff, 0), (0x00800000, 0), (0x7f7fffff, 0x7c00), (0x7f800000, 0x7c00)]
ties += [(bits | 1 << 31, half | 1 << 15) for bits, half in ties]
ties += [(bits, 0x7e00) for bits in [0x7f800001, 0x7fbfffff, 0x7fc00000, 0x7fffffff, 0xff800001, 0xffc00000, 0xffffffff]]
number = random.Random(2)
for _ in range(20000):  # all sizes, and then only those near the numbers of f16
    for bits in [number.getrandbits(32), number.getrandbits(23) | number.randint(100, 144) << 23 | number.getrandbits(1) << 31]:
        x = struct.unpack('<f', struct.pack('<I', bits))[0]
        if x == x:
            half = (struct.unpack('<H', struct.pack('<e', x))[0] if abs(x) < 65520 else
                    0x7c00 | bits >> 31 << 15)
            ties.append((bits, half))
for (bits, expected), answer in zip(ties, cast('f16', [bits for bits, _ in ties])):
    assert answer == expected, f'to_f16 of {bits:08x}: {answer:04x}, not {expected:04x}'
# A graph with both conversions has the numbers of one after the other.
for part in [ties[:2000], ties[-2000:]]:
    assert value(f'f32;{len(part)};2;0:0,27:0:2,27:1:1', [bits for bits, _ in part]) == [converted[half] for _, half in part]
for bad in [['f32', '3c0'], ['f16', '3f80000'], ['f16', '3F800000'], ['i32', '0000'], ['f32'], ['f32', '', '']]:
    run = subprocess.run([binary, 'cast', *bad], text=True, capture_output=True, timeout=10)
    assert (run.returncode, run.stdout) == (3, ''), (bad, run)
conversions = 2*len(converted) + len(ties)


def request(number, args):
    args = [arg.encode() for arg in args]
    return ' '.join(map(str, [number, *map(len, args)])).encode() + b'\n' + b''.join(args)


def serve(text):
    return subprocess.run([binary, 'serve'], input=text, capture_output=True, timeout=60)


# One process that gets all of these requests says the same as one process for each.
run = serve(b''.join(request(k, args) for k, (args, _) in enumerate(seen)))
assert (run.returncode, run.stderr) == (0, b''), run.stderr
answers = run.stdout.decode().splitlines(keepends=True)
assert answers == [f'{k} {words}' for k, (_, words) in enumerate(seen)]
# The same process with the plan once and then only what comes before it. It says the same about each run as for
# the complete evidence, and names the plans that it does not know.
runs_of = {}
for args, words in seen:
    start = 2 if args[0] == 'queue' else 5 + int(args[4]) if args[0] == 'steps' and args[4].isdigit() else 0
    if start and len(args) >= start + 5:
        runs_of.setdefault(tuple(args[start:]), []).append((args[:start], words))
requests = [['with', str(k), *start] if step else ['plan', str(k), *kept] for k, (kept, runs) in enumerate(runs_of.items())
            for step, start in [(1, runs[0][0]), (0, None), *((1, start) for start, _ in runs)]]
run = serve(b''.join(request(k, args) for k, args in enumerate(requests)))
assert (run.returncode, run.stderr) == (0, b''), run.stderr
answers = [line.split(' ', 1)[1] for line in run.stdout.decode().splitlines(keepends=True)]
assert len(answers) == len(requests)
runs = 0
for verdicts in runs_of.values():
    first, plan_, *answers = answers
    found, answers = answers[:len(verdicts)], answers[len(verdicts):]
    assert first == 'unknown plan\n'
    for (start, words), answer in zip(verdicts, found):
        if plan_ == 'scone16 accepted\n':
            assert answer == words, (start, answer, words)
            runs += 1
        else:
            assert answer == 'unknown plan\n' and 'accepted' not in words, (start, answer, words)
assert runs > 150, runs
# After an answer to a good request, a bad one ends the process without another answer.
good, words = next((args, words) for args, words in seen if words == 'scone16 accepted\n')
for bad in [b'\n', b'2\n'[:1], b'x 3\nabc', b'2 -1\n', b'2 5\nabc', b'2 1\n\xff', b'2  1\na']:
    run = serve(request(1, good) + bad)
    if bad == b'2':  # the last line needs no end, and this one has no arguments
        assert run.stdout.decode() == f'1 {words}2 malformed evidence\n', run
    else:
        assert run.returncode and run.stdout.decode() == f'1 {words}', (bad, run)
print(f'Lean graph, plan, code, Metal source, dispatch geometry, queue lifetimes and u32 boundaries: {count} checks passed')
print(f'runs of kept plans, with the verdicts of the complete evidence: {runs}')
print(f'f32 results of Lean and of the reference: {compared} compared')
print(f'conversions between f32 and f16: {conversions} compared')
