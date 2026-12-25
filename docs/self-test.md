# Self-test

SconeML promises the same bits on the CPU and on every GPU. Its tests run on an Apple M1 and
on the machines of GitHub. The command line tool can check any other machine, from the
version after 0.4.0 on:

```sh
sconeml --self-test
```

```text
SconeML 0.5.0-dev, macOS 15.5, Apple M1

elementwise operations    ok
elementary functions      ok
sums and extrema          ok
movements                 ok
products of matrices      ok
larger programs           ok
training                  ok
compute kernels           ok
fast matmul               ok  largest error: 0.021 of the bound
step times                ok  12 steps: 0.060 ms, one by one 0.089 ms

All 46 programs gave the right results on the CPU and the GPU, in 12.5 s.
```

It needs no files and writes none. The first run takes about half a minute on an M1, since
Metal compiles all kernels, and later runs about 10 s. The exit status is 0 if everything is right and 1
otherwise. Without a GPU that SconeML can use, only the CPU is checked, and the last line says
so; `sconeml --capabilities` tells whether there is one.

If something is wrong, lines below the group name the program, the backend or matmul kernel,
how many numbers differ and the first of them. Please
[report](https://github.com/kingfolk/SconeML/issues) that with the whole output.

## What it checks

The programs and their inputs are always the same, and the source of the self-test has a
digest of the right results of each. The digests were made on an M1, where the CPU and the
GPU agree.

- The CPU must give results with these digests.
- The GPU must give the same bits with the backends `metal`, `resident` and `optimized`.
  Products also run with every [kernel](blocked-matmul.md) that `Measured` can choose.
- The inputs are ordinary numbers, all bit patterns, and those that devices treat
  differently: around the smallest number, around 1, the largest ones, infinity, NaN and
  zeros of both signs. Products and sums of tiny numbers are included. Only the sign and
  payload of a NaN may differ.
- The training runs 150 steps in a [session](metal-sessions.md), each of which reads the
  weights of the one before on the device without waiting.
- [Compute kernels](kernels.md) with shared memory, barriers, atomics, SIMD groups and vectors
  must agree with the interpreter, with and without index checks.
- [`Fast`](fast-matmul.md) may round differently, so its errors must stay within their bound.
  A GPU without matrix instructions computes exactly instead, and the line says so.
- The device must return [step times](step-times.md).

It is no replacement for the [tests](testing.md), which cover far more programs, sizes and
errors. It answers whether this GPU, its driver and its compiler do what SconeML relies on.

## Changing it

The programs are in `src/tools/SelfTest.cpp`. A new one starts with the digest 0. The
self-test then reports the digests that it finds, and the new one may be entered if the CPU and
the GPU agree. If the digest of an existing program changes, results have changed for users
too. The names of programs and inputs choose the random numbers, so a new name also changes
the digest.

`self_test_contracts` changes one number in each group and expects that the self-test finds
it.
