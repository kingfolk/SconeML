# Elementary functions (M24)

`sqrt`, `exp`, `log` and `tanh` are elementwise f32 operations. They have their
own accuracy profile, `f32-elementary-1`, because unlike `+ - * /` most of them
are not correctly rounded.

| Function | Maximum error | Exact result below 2^-126 |
| --- | --- | --- |
| `sqrt` | correctly rounded (0.5 ulp) | cannot occur |
| `exp` | 0.70 ulp | `+0` |
| `log` | 0.82 ulp | cannot occur |
| `tanh` | 1.47 ulp | cannot occur |

- The bits of every result are part of the profile: the CPU and every Metal
  backend return the same ones. A change of any bit needs a new profile name.
- Operands are normalized to signed FTZ first, and results are never subnormal.
- `exp(+-0) = 1`, `log(1) = +0`, `log(+-0) = -inf`, `sqrt(-0) = -0`,
  `tanh(-0) = -0`. Negative operands of `log` and nonzero negative operands of
  `sqrt` give NaN. NaN operands give NaN with unspecified payload.
- Other operations of the same program keep the exact `f32-ftz` profile.

| Source and PPX | OCaml function | C operation |
| --- | --- | --- |
| `sqrt` | `square_root` | `SCONEML_SQRT` |
| `exp` | `exponential` | `SCONEML_EXP` |
| `log` | `logarithm` | `SCONEML_LOG` |
| `tanh` | `hyperbolic_tangent` | `SCONEML_TANH` |

C clients use `sconeml_builder_unary`. The OCaml names do not hide `Stdlib.exp`
and `Stdlib.log` after `open Scone`. In source text the names are operations
only before `(`.

```ocaml
(* Softmax over the last axis of a [2; 4] tensor. *)
[%scone fun x ->
  let e = exp x in
  e / reshape ~shape:[|2;1|] (sum ~axis:1 e)]
```

## Implementation

One file, `src/tensor/ElementaryF32.inc`, is compiled as C++ for the CPU and
embedded as source in Metal kernels. It uses only operations that both targets
round correctly: `+`, `-`, `*`, `/`, `sqrt` and an explicit `fma`. Metal's own
`exp`, `log` and `tanh` are not used, since their bits may differ by device.
`test/reference/fit_elementary.py` recomputes the polynomial coefficients.

In the IR they are the MLIR `math` operations without fast-math flags. The CPU
path replaces them by calls, and the Metal exporter by calls of the embedded
functions. They take part in map fusion like other element operations.

Median warm session calls on 1024x1024 inputs on Apple M1, 41 samples
(`build/session_benchmark 41 exp_1m`; observations, not thresholds):

| Workload | Call | GPU |
| --- | ---: | ---: |
| `exp(a)` | 0.74 ms | 0.07 ms |
| `log(a*a)` | 0.67 ms | 0.08 ms |
| `tanh(a)` | 0.75 ms | 0.13 ms |
| softmax over rows, four dispatches | 1.12 ms | 0.48 ms |

## Verification

`elementary_contracts` measures errors against binary64 `libm` and compares the
CPU JIT and Metal bit by bit. By default it uses about a million arguments and
the neighborhoods of all branch points. The exhaustive mode covers all 2^32
arguments in under a minute on Apple M1; the table above records its result:

```sh
build/elementary_contracts --require-metal --exhaustive
```

Correct rounding of `sqrt`, division and `fma` on Metal is a requirement of this
profile. It was confirmed for these functions on Apple M1 only.
