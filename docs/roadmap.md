# Roadmap

Version 0.5.0 is in development; the [changelog](../CHANGELOG.md) names what it has so far.
Everything planned up to M46 is [done](history/milestones.md). These are ideas for later, not
promises:

- `sconeml --self-test`, which checks the results on GPUs other than the M1 of the
  measurements.
- Reference pages of the OCaml interface, made from its comments.
- GPU backends for other hardware. All shaders of tensor programs but those of
  [`Fast`](fast-matmul.md) come from the [kernel form](kernels.md#text-form-and-c-abi), so a
  backend has to translate that form and provide memory and launches.
