# Compute kernels in OCaml

`let%kernel` writes a GPU kernel in ordinary OCaml syntax, with explicit thread
indices, address spaces, barriers and SIMD-group operations. Tensor programs
(`[%scone ...]`) say what to compute. Kernels say how the threads compute it.

```ocaml
module C = Scone.Compute

let%kernel saxpy (x : f32 input) (y : f32 output) (a : f32) =
  let i = global_id.x in
  if i < Array.length y then
    y.(i) <- a * x.(i) + y.(i)

let () =
  let kernel = C.compile ~group:(64,1,1) saxpy in
  let x = C.Buffer.of_array C.F32 (Array.init 1000 float)
  and y = C.Buffer.create C.F32 1000 in
  C.launch kernel ~groups:(C.groups_for kernel ~threads:(1000,1,1)) x y 2.;
  assert ((C.Buffer.to_array C.F32 y).(10) = 20.)
```

The kernel's parameters also give the type of its launch: here
`f32 Buffer.t -> f32 Buffer.t -> float -> unit`. Wrong elements, a write to an
input or an i32 index are OCaml type errors at the source line.

## Language

| Syntax | Meaning |
| --- | --- |
| `(x : f32 input)`, `(y : f32 output)`, `(a : f32)` | device buffer to read, to read and write, and a number; see the element types below |
| `1`, `1l`, `1.0`, `1.0h`, `true` | `u32`, `i32`, `f32`, `f16`, `bool`; there are no implicit conversions |
| `+ - * / mod`, comparisons, `&&`, <code>&#124;&#124;</code>, `not` | the same operators for every number type; `+.` and its relatives require f32 |
| `land lor lxor lnot lsl lsr asr` | bits of i32 and u32 |
| `min max minimum maximum abs fma floor sqrt exp log tanh` | `exp`, `log` and `tanh` are the [M24 functions](elementary-functions.md) |
| `to_f32 e`, `to_i32x4 e`, `bits_u32 e`, ... | value conversion to any element type, and the same bits as another type of that size |
| `vec2 a b`, `vec4 a b c d`, `splat2 a`, `splat4 a`, `v.x` to `v.w` | vectors from numbers, or from one number for all components, and a component |
| `x.(i)`, `x.(i) <- e`, `Array.length x` | array access with u32 indices |
| `let r = ref e in`, `!r`, `r := e` | a variable per thread |
| `let s = shared f32 64 in`, `let t = local f32 8 in` | an array per group, and one per thread |
| `if`, `for ... to/downto`, `while`, `let`, `let f a b = ...` | as in OCaml; `if` with `else` is also a value |
| `global_id.x`, `local_id.y`, `group_id.z`, `group_count.x`, `global_count.x` | positions and sizes; also `local_index`, `lane`, `lane_count`, `subgroup_id` |
| `requires (n <= Array.length x)` | a condition that every launch must meet; see [verification](kernel-verification.md#requirements) |
| `barrier ()`, `storage_barrier ()` | wait for the group, then see its writes to shared arrays, or also to buffers |
| `atomic_add a i e`, `atomic_min`, `atomic_max` | on i32 and u32 outputs and shared arrays; give the old value |
| `subgroup_sum`, `_min`, `_max`, `_prefix_sum`, `_any`, `_all`, `_broadcast e 0`, `_shuffle e lane` | over the threads of a SIMD-group that execute the statement; the prefix excludes the thread itself |

`let%cube` defines a function over kernel values that kernels can call. It is
expanded at each call. A body that ends in an `if` between two unit calls needs
a `: unit` annotation.

## Vectors and half precision

Elements are the numbers `f32`, `f16`, `i32`, `u32` and the vectors `f32x2`,
`f32x4`, `f16x2`, ... of two or four of them. A thread that handles four values at
once needs fewer loads, bounds checks and threads:

```ocaml
let%kernel scale_rows (x : f16x4 input) (factor : f16 input) (y : f16x4 output) (columns : u32) =
  let i = global_id.x in
  y.(i) <- splat4 factor.(i / columns) * x.(i) + splat4 0.5h

let run kernel (x : C.f16 C.Buffer.t) factor (y : C.f16 C.Buffer.t) ~columns =
  let vectors = C.Buffer.view C.(X4 F16) in
  C.launch kernel ~groups:(C.groups_for kernel ~threads:(C.Buffer.length x / 4,1,1))
    (vectors x) factor (vectors y) (columns / 4)
```

- Operators and functions work on each component. Comparisons, conditions, atomics
  and kernel parameters take single numbers. All components shift by one u32.
- `Buffer.view` gives the same memory another element type without a copy. `v.z`
  of a vector of two is an OCaml type error.
- f16 results are rounded once from the exact result, and subnormals are kept;
  `exp log tanh` round the f32 result. Host values are OCaml floats. Values from
  65520 on become infinite.

## Specialization

A kernel is built when `compile` runs its definition, so OCaml code can decide
its shape. Labelled parameters are host values:

```ocaml
let%cube polynomial ~coefficients (x : f32) =
  let result = ref 0.0 in
  (for%comptime k = 0 to Array.length coefficients - 1 do
    result := fma !result x [%comptime (coefficients.(k) : float)]
  done);
  !result

let%kernel evaluate ~coefficients (x : f32 input) (y : f32 output) =
  y.(global_id.x) <- polynomial ~coefficients x.(global_id.x)

let quadratic = Scone.Compute.compile (evaluate ~coefficients:[|1.; -2.; 0.5|])
```

- `for%comptime` unrolls a loop; its counter is a number in kernel code.
- `if%comptime c then ... else ...` keeps one branch. `let%comptime x = e in`
  names a host value.
- `[%comptime e]` inserts an `int` as u32. Write `[%comptime (e : float)]`,
  `(e : int32)` or `(e : bool)` for the other types.
- `[%host e]` inserts a kernel value or function that OCaml code computed. In a
  type, `([%host element] input)` takes the element type from a host value, for
  kernels that are generic over it.

The functions behind the syntax are public in `Scone.Compute`, so kernels can also
be written or generated without the PPX.

## Semantics

- **Total operations.** Integers wrap. Division and `mod` by zero give 0, and
  `min_int / -1` wraps. Shift counts are taken modulo 32. Conversions from f32
  round toward zero and saturate, and NaN gives 0. `min a b` is
  `if b < a then b else a`. `minimum` and `maximum` are those of
  [tensor programs](elementwise-operations.md): -0 is less than +0, a NaN gives
  a NaN, and subnormal f32 numbers count as zeros. They differ only for floats.
- **f32 and f16.** `+ - * / sqrt fma` are correctly rounded and never contracted.
  The device may flush subnormal f32 operands and results. It may also leave out an operation
  that changes no other number, such as `x *. 1.`, and then a subnormal `x` stays.
- **Bounds.** A load outside an array gives 0 and a store there does nothing.
  The check is omitted where the index provably stays inside, such as
  `s.(local_index)`. `compile ~checked:false` removes all checks; an index
  outside is then undefined.
- **Loops** compare their bounds as signed numbers, so `for i = 0 to n - 1` runs
  zero times for `n = 0`.
- **Barriers** must be reached by all threads of a group. The compiler rejects
  them where a condition or a loop bound depends on a thread or on written memory.
- **Laziness.** `&&`, `||` and `if` evaluate only what they need.
- **Order.** A launch returns without waiting. Launches take effect in order,
  and buffer reads wait for the launches they depend on. See
  [device tensors](device-tensors.md) for commands, failures, memory and
  sessions that share buffers with kernels.

Shared arrays start undefined, and two threads must not access an element without
a barrier between them if one of them writes. The `CPU` backend checks this: it
interprets the kernel, one group after another with its threads in lockstep, and
reports data races, undefined reads and endless loops with the thread and line:

```text
kernel race blur.ml:4:5: thread (1,0,0) of group (0,0,0): data race on y[0] with the write at blur.ml:4:5
```

It is a slow reference for tests. [Verification](kernel-verification.md) excludes
these errors and outer indices for all inputs and sizes instead, given what `requires`
states about a launch. The interpreter has 32 lanes unless
`~subgroup` requires another number; the device decides otherwise, and
`compile ~subgroup:32` fails if the pipeline has a different width.

## Text form and C ABI

OCaml passes the kernel as text, which other frontends can produce too.
`Scone.Compute.text` shows it and `Scone.Compute.source` shows the Metal source.

```text
(kernel saxpy (group 64 1 1)
(input x f32)
(output y f32)
(parameter a f32)
;@ demo.ml:4:3
(let i.1 (global_id 0))
(if (lt i.1 (length y)) (then
(store y i.1 (add (mul a (load x i.1)) (load y i.1))))))
```

```text
KERNEL    (kernel NAME (group X Y Z) [(subgroup N)] BUFFER* {PARAMETER | SHARED | (requires E)}* STATEMENT*)
          (input NAME T)  (output NAME T)  (parameter NAME T)  (shared NAME T COUNT)
STATEMENT (let NAME E)  (var NAME E)  (set NAME E)  (array NAME T COUNT)
          (store ARRAY INDEX E)  (if E (then S*) [(else S*)])
          (for NAME FIRST LAST INVARIANT* S*)  (while (test S* E) INVARIANT* S*)
          (barrier)  (storage_barrier)
INVARIANT (invariant E)  where E may also have (partial T OUTPUT (E*) E)
T         f32 f16 i32 u32, and with x2 or x4 a vector: f16x4
E         NAME  (u32 N)  (i32 N)  (f32 0xBITS)  (f16 0xBITS)  (bool true)
          (vector T E...)  (component E N)
          (load ARRAY INDEX [N])  (length ARRAY)  (select E E E)  (convert T E)  (bits T E)
          add sub mul div rem neg abs min max minimum maximum fma floor sqrt exp log tanh
          and or xor not shl shr lt le eq ne
          (global_id AXIS) local_id group_id group_count global_count (local_index) (lane) (lane_count) (subgroup_id)
N         a decimal number, also for u32; BITS are hexadecimal
LET ONLY  (atomic_add ARRAY INDEX E) atomic_min atomic_max
          (subgroup_sum E) subgroup_min subgroup_max subgroup_prefix_sum subgroup_any subgroup_all
          (subgroup_broadcast E (u32 LANE)) (subgroup_shuffle E LANE)
```

A `;@ ` comment names the source position of the statements after it. A kernel has
at most 30 buffers, 256 parameters and 1024 threads per group. `vector` takes every
component or one for all. `(load ARRAY INDEX N)`, for an array of numbers and N = 2 or 4,
loads N neighbours as a vector, each as if by its own load. An
[`invariant`](kernel-equality.md#all-sizes) helps a proof and changes nothing else. `lt le eq ne` compare vectors
by component; `select` takes the result to choose components, `component` takes one of it,
and no other operation accepts it.

`sconeml check` [proves](kernel-check.md) kernels in this form on the command line.
C clients use `sconeml_kernel_create`, `sconeml_kernel_launch` and the
`sconeml_buffer_*` functions of [ABI 1](c-api.md). In C++,
`src/kernel/KernelProgram.h` declares the verified form and its Metal exporter,
and `src/kernel/KernelRuntime.h` the two backends.

## Relation to CubeCL

| CubeCL | SconeML |
| --- | --- |
| `#[cube]` functions that build IR when called | `let%cube` |
| `#[cube(launch)]` with a typed launch function | `let%kernel`, `compile`, `launch` |
| `Line` and `f16` | `f32x4` and the other vectors, `f16` |
| `Array`, `SharedMemory`, scalar arguments | `input`/`output`, `shared`, parameters |
| `#[comptime]` arguments and `#[unroll]` | labelled parameters, `for%comptime`, `if%comptime` |
| `CUBE_POS`, `UNIT_POS`, `ABSOLUTE_POS`, `CUBE_COUNT` | `group_id`, `local_index`, `global_id`, `group_count` |
| plane operations | `subgroup_*` |
| checked and unchecked launches | `~checked` |

CubeCL also has more element types and more backends, and chooses the length of a
`Line` when it compiles a kernel; here a kernel over `[%host element]` does. A further
backend here needs an exporter for the text form and has the interpreter
as its reference.

## Measurements

Median launch including the wait, 41 samples on Apple M1, from
`bench/kernel_bench.exe 41`. [Raw data](benchmarks/m25-m1.csv). These are
observations, not thresholds.

| Kernel | Checked | Unchecked |
| --- | ---: | ---: |
| one thread | 0.22 ms | |
| `saxpy`, 2^20 elements | 0.40 ms | 0.53 ms |
| sums of 4096 groups of 256, SIMD-group sums | 0.31 ms | 0.26 ms |
| `matmul` 512x512, 16x16 tiles | 1.03 ms | 1.00 ms |
| `matmul` 1024x1024, 16x16 tiles | 6.30 ms | 5.38 ms |

With vectors and f16, from [another run](benchmarks/m30-m1.csv). `x4` threads load and
compute four values at once:

| Kernel | f32 | f32x4 | f16 | f16x4 |
| --- | ---: | ---: | ---: | ---: |
| `y <- 0.5 x + y`, 2^20 numbers | 0.45 ms | 0.45 ms | 0.25 ms | 0.26 ms |
| matmul 512x512, 8x8 threads per group | 1.06 ms | 1.13 ms | | 0.46 ms |
| matmul 1024x1024, 8x8 threads per group | 6.08 ms | 4.33 ms | | 2.34 ms |

The built-in exact `matmul` of tensor programs spends 5.5 ms on the GPU at
1024x1024. About 0.2 ms of every launch is submission and waiting, which explains
why the small kernels vary between columns. Without the range analysis that omits
bounds checks, the checked 1024x1024 product took 25.8 ms.
