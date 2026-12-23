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

The older kernels normalize every operand, product and accumulator, and test
each product with a 64-bit significand multiplication. The blocked kernel works
in chunks of 32 inner steps. It first runs plain multiply-add while tracking the
smallest nonzero operand exponent of each side. If both sides are normal and
their biased exponents sum to at least 152, no normalization could have acted:

- Every nonzero product has magnitude at least 2^-102, so it is a multiple of
  2^-125.
- If the accumulator is at least 2^-103 in magnitude, both addends are multiples
  of 2^-126. Their exact sum is zero or normal.
- Otherwise the sum exceeds 2^-103 in magnitude.
- The accumulator starts at +0, and nearest rounding never turns it into -0.

If the test fails, the chunk restarts from its saved accumulator with every
normalization applied. That path uses only 32-bit arithmetic: a product rounded
to exactly 2^-126 was tiny before rounding exactly when the low word of its
significand product is negative.

The argument relies on safe math and disabled FP contraction, as all f32 kernels
here do.

## Measurements

Median GPU time on Apple M1, observational. The first table uses normally
distributed operands in warm C++ sessions (21 samples).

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

`matmul_blocked_contracts` compares 56 shape/data combinations with the CPU JIT
and the baseline kernel. The kernel also runs the independent rational fixtures
of `compiled_matmul_acceptance` and `resident_tensor_acceptance`.
