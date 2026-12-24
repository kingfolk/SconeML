# Fast f32 matmul (M29)

By default an f32 matmul on Metal has the same bits as on the CPU. The kernel
`Fast` gives that up for speed: it uses the SIMD-group matrix instructions of
Apple GPUs, which may fuse a product with the following sum.

```ocaml
open Scone

let () =
  let program = Kernel.compile F32 [|"a",[|64;64|];"b",[|64;64|]|] [%scone fun a b -> matmul a b] in
  let session = Session.create ~backend:Optimized ~kernel:Fast program in
  let ones = tensor_f32 ~shape:[|64;64|] (Array.make 4096 1.) in
  assert ((values_f32 (Session.run session [|"a",ones;"b",ones|])).(0) = 64.);
  Session.close session;
  close_program program
```

It is `SCONEML_FAST` in C, `MatmulKernel::Fast` in C++ and `--kernel fast` on the
command line, and valid wherever `Auto` is.

## What changes

- Only matmuls change, and only on Metal. Other operations keep their exact
  results, and so does the `CPU` backend.
- A matmul with fewer than 8 rows or columns in its result runs as under `Auto`,
  with exact results. So does every matmul on a GPU without these instructions
  (before the Apple7 family, that is, before A14 and M1).
- Results of the same program on the same device repeat. Other devices, shapes
  and later versions of SconeML may round differently.
- If neither tiny values nor overflow are involved, each output differs from the
  exact result by at most (K+1) * 2^-24 times the sum of the magnitudes of its K
  terms. The default kernels have such a bound too. Apple does not specify the
  rounding of these instructions; the tests check the bound on the device.
- Matmuls whose products and partial sums are all exact, such as those of small
  integers, equal the CPU.
- Infinities and NaNs reach the same outputs as on the CPU, unless a partial sum
  overflows.

## Kernel

A SIMD group of 32 threads owns a block of 8x8 fragments of the result and keeps
them in registers. Each step loads 8 columns of the left and 8 rows of the right
operand directly from device memory. Copying operands to threadgroup memory
first, as many implementations do, was slower in every probe on M1.

Blocks have 8, 16 or 32 columns and up to 64 rows. The larger ones load less per
output, but need enough outputs to occupy the device: the kernel takes the largest
block that leaves at least 96 SIMD groups, counting all batches. Each row of blocks
reads the whole right operand, so blocks of 64 rows (M38) halve the traffic for
weights that exceed the caches.

A block that would pass the end of the result moves back inside, so it can still
load directly, and stores only the outputs that no other block owns. If K is not
a multiple of 8, the last step pads both operands with zeros.

## Measurements

Median time per matmul on Apple M1, as for [measured selection](autotune.md):
the middle of three rounds of `matmul_bench.ml`
([all data](benchmarks/m29-matmul-m1.csv)).

| Rows x inner x columns | `Auto` | `Measured` | `Fast` |
| --- | ---: | ---: | ---: |
| 32x32x32 | 0.013 ms | 0.012 ms | 0.012 ms |
| 64x64x64 | 0.016 ms | 0.016 ms | 0.012 ms |
| 128x128x128 | 0.033 ms | 0.032 ms | 0.017 ms |
| 256x256x256 | 0.150 ms | 0.151 ms | 0.076 ms |
| 512x512x512 | 0.683 ms | 0.683 ms | 0.260 ms |
| 1024x1024x1024 | 4.49 ms | 4.48 ms | 1.26 ms |
| 10x784x128 | 0.139 ms | 0.110 ms | 0.021 ms |
| 64x1024x64 | 0.085 ms | 0.077 ms | 0.032 ms |
| 1024x64x1024 | 0.409 ms | 0.410 ms | 0.207 ms |
| 1x1024x1024 | 0.080 ms | 0.066 ms | 0.080 ms |
| 1024x1024x1 | 0.082 ms | 0.082 ms | 0.082 ms |

These times include submission. In a separate probe of GPU time alone,
1024x1024x1024 took 1.12 ms, against 1.21 ms for `MPSMatrixMultiplication`.

`matmul_fast_contracts` covers every block size, extents around multiples of 8,
batches, exact integer results, the error bound and special values.
