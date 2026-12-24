# Blocked f32 matmul (M21)

`MatmulKernel::Blocked` computes the same bits as the baseline, tiled and CPU
implementations: ascending k, separate rounding of each product and sum, no FMA,
and signed flush-to-zero with tininess detected before rounding. NaN payloads
remain unspecified. `MatmulKernel::Auto` selects it for every shape.

Each thread owns up to 4x4 outputs and keeps them in registers, so one
iteration loads eight operands for sixteen multiply-adds. A threadgroup has 8x4
threads. Blocks shrink to the matrix extent for vectors and small matrices.
Since M27, `Auto` uses 2x2 blocks for small results, and `Measured` selects the
block size on the device; see [measured selection](autotune.md).

## Omitting normalization without changing results

The older kernels normalize every operand, product and accumulator. The blocked
kernel works in chunks of 32 inner steps. It first finds the smallest nonzero operand exponent
of each side in the chunk. If both sides are normal and their biased exponents sum
to at least 152, no normalization could act, and plain products and sums suffice:

- Every nonzero product has magnitude at least 2^-102, so it is a multiple of
  2^-125.
- If the accumulator is at least 2^-103 in magnitude, both addends are multiples
  of 2^-126. Their exact sum is zero or normal.
- Otherwise the sum exceeds 2^-103 in magnitude.
- The accumulator starts at +0, and nearest rounding never turns it into -0.

If the test fails, the chunk applies every normalization. That path uses only
32-bit arithmetic: a product rounded to exactly 2^-126 was tiny before rounding
exactly when the low word of its significand product is negative. Since M43 the older
kernels test their products in this way too, instead of with 64-bit numbers.

An f16 operand needs no test. Its smallest nonzero numbers have the biased f32
exponent 103, so an f32 operand passes from 49, that is, 2^-78. Products of two f16
operands are exact and never tiny: they need no test and can fuse with the sum.

The argument relies on safe math and disabled FP contraction, as all f32 kernels
here do.

## Loading and testing (M38)

Since M38, four neighbours load as one vector: four terms of a row, or four rows or
columns of a term, whichever are contiguous. Blocks at the end of the result move
back inside, so that these loads stay in the matrix.

The test comes before a chunk, not with it. The eight threads that share rows
divide the left operand among them, the four that share columns the right one, and
the SIMD group combines the results. Until M37 every thread tested all its operands
and kept a copy of its accumulators to restart from, which took as long as the
arithmetic. Where at most 16 outputs use an operand whose terms lie apart, as in a
row times a matrix, a second load would cost more than it saves. There each thread
tests the four terms that it holds.

GPU time relative to M37 on an Apple M1: medians of paired samples in random order, on a
machine busy with other work ([data](benchmarks/m38-m1.csv), with the times).

| Rows x inner x columns | f32 x f32 | f32 x f16 | f16 x f16 |
| --- | ---: | ---: | ---: |
| 256x256x256 | 0.84 | 0.57 | 0.78 |
| 512x512x512 | 0.79 | 0.60 | 0.77 |
| 1024x1024x1024 | 0.80 | 0.61 | 0.76 |
| 64x768x3072 | 0.83 | 0.59 | 0.77 |
| 256x1024x4096 | 0.65 | 0.65 | 0.35 |
| 512x2048x4096 | 0.67 | 0.61 | 0.38 |
| 1x768x3072 | 0.94 | 0.64 | 0.69 |
| 1x768x50257 | 1.00 | 0.87 | 0.94 |

`Auto` takes blocks of 8x4 outputs since M38 if the right operand has 4 MiB or more, such
as large weights, and the result has at least 32 rows and enough blocks. Every row of
blocks reads the whole right operand, and the caches cannot keep it. `Measured` follows
`Auto` there, because the limited extents that it measures would not show this.

## As a verified kernel (M43)

Since M43 the kernel is written in the [kernel form](kernels.md#text-form-and-c-abi), as are
the tiled one and the baseline, and the Metal source follows from that. The tests
[prove](kernel-verification.md#built-in-matmuls) that it has no data race and no index outside
a buffer, whatever the sizes. A thread now adds the products of up to four columns as one
vector.

This made blocks of 4x4 outputs faster than 8x4 for large weights and few rows. `Auto` now
takes 8x4 only if, in addition, blocks of 4x4 would load more than 1 GiB from the right
operand: its bytes, times a quarter of the rows of the result.

GPU time of `Auto` relative to M42 on an Apple M1, best of 27 samples in three processes for
each version, in turn. All results have the same bits.

| Rows x inner x columns | f32 x f32 |
| --- | ---: |
| 256x256x256 | 0.81 |
| 256x256x256, one operand transposed | 0.84 |
| 512x512x512 | 0.95 |
| 1024x1024x1024 | 0.95 |
| 1280x1280x1280 | 0.92 |
| 2048x2048x2048 | 1.23 |
| 128x768x3072 | 0.95 |
| 512x768x3072 | 1.11 |
| 256x1024x4096 | 1.26 |
| 512x2048x4096 | 1.02 |

Products with f16 operands take 0.8 to 1.05 of the time. The two slow cases have rows of
both operands that lie a multiple of 4 KiB apart. Other block extents do not avoid that: the
best ones measured take 1.13 (8x2) and 1.14 (8x4).

## Measurements

These older measurements led to the kernel. They are median GPU times on Apple M1,
observational. The first table uses normally distributed operands in warm C++
sessions (21 samples).

| Shape | Baseline kernel | Blocked |
| --- | ---: | ---: |
| 512x512x512 | 4.43 ms | 0.99 ms |
| 1024x1024x1024 | 35.30 ms | 5.31 ms |

The second table compares kernels in a standalone probe with 12 consecutive
dispatches, which keeps the GPU clock high. "Boundary" operands force the exact path in almost every chunk.

| Shape and operands | Tiled16 | Blocked |
| --- | ---: | ---: |
| 512x512x512, normal | 3.62 ms | 0.56 ms |
| 512x512x512, boundary | 3.62 ms | 2.15 ms |
| 129x257x127, normal | 0.260 ms | 0.123 ms |
| 129x257x127, boundary | 0.260 ms | 0.331 ms |
| 64x64x64, normal | 0.021 ms | 0.027 ms |
| 64x64x64, boundary | 0.021 ms | 0.063 ms |

Small matrices with many tiny operands are therefore slower than Tiled16. The
difference is below 0.1 ms, less than command submission. Select `Tiled16`
explicitly if a workload is dominated by such data.

`matmul_blocked_contracts` compares over 2500 combinations of shape, block, data,
element types and transposed operands with the CPU JIT and the baseline kernel. Some
data have sums that are tiny and negative in a single chunk: there a wrong test shows
as -0. The kernel also runs the independent rational fixtures
of `compiled_matmul_acceptance` and `resident_tensor_acceptance`.
