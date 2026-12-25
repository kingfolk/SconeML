"""Expected results of the tasks, computed without SconeML, and launches to compare with.

Each result follows the documents of the language, not its implementation: numbers are Python
floats, rounded after every operation. This is exact for + - * and sqrt, since a double has more
than twice as many digits as an f32 number.
"""
import ctypes
import itertools
import math
import random
import struct

NAN = {'f32': 0x7fc00000, 'f16': 0x7e00}
FORMAT = {'i32': 'i', 'f32': 'f', 'f16': 'e'}


def f32(x):
    return ctypes.c_float(x).value


def f16(x):
    try:
        return struct.unpack('<e', struct.pack('<e', x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def i32(x):
    return (x + 2**31) % 2**32 - 2**31


def root(x):
    return x if x != x else math.nan if x < 0 else math.sqrt(x)


def dot(pairs):
    """The sum of products in ascending order, as in docs/matmul-execution.md."""
    total = 0.0
    for a, b in pairs:
        total = f32(total + f32(a * b))
    return total


def tree(values):
    """Pairs of pairs in chunks of 256, as in docs/sum-execution.md."""
    values = [x + 0.0 for x in values]
    while True:
        values += [0.0] * (-len(values) % 256)
        for _ in range(8):
            values = [f32(a + b) for a, b in zip(values[::2], values[1::2])]
        if len(values) == 1:
            return values[0]


def greatest(values):
    if any(x != x for x in values):
        return math.nan
    return max(values, key=lambda x: (x, math.copysign(1, x)))


def product(s, a, b, c=lambda column: None):
    result = []
    for row, column in itertools.product(range(s['m']), range(s['n'])):
        total = dot((a(row, t), b(t, column)) for t in range(s['k']))
        result.append(total if c(column) is None else f32(total + c(column)))
    return result


def rows(x, count):
    return [x[i * count:(i + 1) * count] for i in range(len(x) // count)]


# From the sizes and the contents of the inputs to the elements of the result.
RESULTS = {
    'affine': lambda s, x: [f32(f32(v * 3) - 0.5) for v in x],
    'clamp': lambda s, x, low, high: [min(max(v, low[0]), high[0]) for v in x],
    'rectify': lambda s, x: [v if 0 < v else 0.0 for v in x],
    'polynomial': lambda s, x: [f32(f32(f32(f32(v * 2) + 1) * v) - 3) for v in x],
    'distance': lambda s, x, y: [f16(root(f16(f16(a * a) + f16(b * b)))) for a, b in zip(x, y)],
    'bias': lambda s, x, b: [f32(v + w) for row in rows(x, s['n']) for v, w in zip(row, b)],
    'transpose': lambda s, x: [v for column in zip(*rows(x, s['n'])) for v in column],
    'row-sums': lambda s, x: [i32(sum(row)) for row in rows(x, s['n'])],
    'column-maxima': lambda s, x: [max(column) for column in zip(*rows(x, s['n']))],
    'dot': lambda s, x, y: [i32(sum(a * b for a, b in zip(x, y)))],
    'squared-errors': lambda s, x, y: [
        i32(sum((a - b)**2 for a, b in zip(v, w))) for v, w in zip(rows(x, s['n']), rows(y, s['n']))],
    'matmul': lambda s, a, b: product(
        s, lambda i, t: a[i * s['k'] + t], lambda t, j: b[t * s['n'] + j]),
    'matmul-half': lambda s, a, b: [f16(v) for v in product(
        s, lambda i, t: a[i * s['k'] + t], lambda t, j: b[t * s['n'] + j])],
    'layer': lambda s, a, b, c: product(
        s, lambda i, t: a[i * s['k'] + t], lambda t, j: b[t * s['n'] + j], lambda j: c[j]),
    'gram': lambda s, a: product(
        {**s, 'm': s['n']}, lambda i, t: a[t * s['n'] + i], lambda t, j: a[t * s['n'] + j]),
    'batched': lambda s, a, b: [v for i in range(s['c']) for v in product(
        s, lambda j, t: a[(i * s['m'] + j) * s['k'] + t], lambda t, j: b[(i * s['k'] + t) * s['n'] + j])],
    'group-sum': lambda s, x: [i32(sum(x))],
    'tree-sum': lambda s, x: [tree(row) for row in rows(x, s['n'])],
    'maxima': lambda s, x: [greatest(row) for row in rows(x, s['n'])],
    'join': lambda s, x, y: x + y,
}


def value(text, sizes):
    """An extent, parameter or number of threads of a specification."""
    return text if isinstance(text, int) else eval(text.replace('/', '//'), {}, dict(sizes))


def count(shape, sizes):
    return math.prod(value(extent, sizes) for extent in shape)


def encode(values, dtype):
    if dtype != 'i32':
        nan = struct.pack('<I' if dtype == 'f32' else '<H', NAN[dtype])
        return b''.join(nan if v != v else struct.pack('<' + FORMAT[dtype], v) for v in values)
    return struct.pack(f'<{len(values)}i', *values)


def decode(data, dtype):
    size = 2 if dtype == 'f16' else 4
    return list(struct.unpack(f'<{len(data) // size}{FORMAT[dtype]}', data))


def number(random, dtype, special):
    """Any i32, or a number whose products and sums cannot be tiny. Some are special."""
    if dtype == 'i32':
        return random.choice((0, 1, -1, 2**31 - 1, -2**31)) if special and random.random() < .1 \
            else random.randrange(-2**31, 2**31)
    if special and random.random() < .1:
        return random.choice((0.0, -0.0, math.inf, -math.inf, math.nan, 1.0,
                              2.0**(15 if dtype == 'f16' else 100)))
    if dtype == 'f16':
        return f16(random.choice((-1, 1)) * random.uniform(1, 2) * 2.0**random.randrange(-6, 8))
    return f32(random.choice((-1, 1)) * random.uniform(1, 2) * 2.0**random.randrange(-20, 20))


def small(spec, sizes, limit):
    buffers = [i['shape'] for i in spec['inputs'].values()] + [o['shape'] for o in spec['outputs']]
    return math.prod(sizes.values()) <= limit * 4 and \
        all(count(shape, sizes) <= limit for shape in buffers)


def launches(spec, seed, number_of_random, numbers=(), limit=20000):
    """Sizes in the supported range: the least, random ones, and those next to `numbers`, which
    should be the numbers in a kernel."""
    choose = random.Random(seed)
    ranges = spec['supports']
    least = {name: low for name, (low, high) in ranges.items()}

    def any_size(fixed=None):
        while True:
            sizes = {name: min(high, int(low * (high / low + 1)**choose.random()))
                     for name, (low, high) in ranges.items()}
            if fixed:
                sizes[fixed[0]] = fixed[1]
            if small(spec, sizes, limit):
                return sizes

    found = [least] + [any_size() for _ in range(number_of_random)]
    for name, (low, high) in ranges.items():
        near = {n + d for n in numbers for d in (-1, 0, 1) if low <= n + d <= high}
        near = [n for n in sorted(near) if small(spec, {**least, name: n}, limit)]
        found += [any_size((name, n)) for n in choose.sample(near, min(8, len(near)))]
    for i, sizes in enumerate(found):
        # Special numbers spread through sums, so that half of the launches have none.
        yield sizes, {
            name: [number(choose, spec['dtype'], i % 2) for _ in range(count(b['shape'], sizes))]
            for name, b in spec['inputs'].items()}
