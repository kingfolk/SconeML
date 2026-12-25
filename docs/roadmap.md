# Roadmap

The [changelog](../CHANGELOG.md) names what each version has.
Everything planned up to M47 is [done](history/milestones.md).

## Version 0.6.0

Programs that write programs need someone who checks the result, and that should not be a
person who reads kernels. The aim of this version: **a person states what a kernel computes, a
tool writes the kernel, and SconeML decides whether to accept it.** The statement is a tensor
program, which has defined bits and is a few lines long.

1. [x] M48: Prove that kernels end and never read undefined memory. Until now a kernel with an
   endless loop passed all proofs.
2. [x] M49: `sconeml check` proves kernels on the command line, without OCaml. It answers in
   JSON, with codes for errors, source positions and launches that fail.
3. [x] M50: Prove that a kernel gives the same bits as a tensor program, for all values of the
   inputs at given sizes, also for the built-in reductions and matmuls.
4. [x] M51: Make cheating useless: fixed statements and sizes that a kernel must accept, a
   check whether a statement is too weak to notice changes of the kernel, and certificates that
   others can check again.
5. [x] M52: `invariant` in loops, stated by the author and checked by the solver, to extend M50
   to all sizes, first for maps, matmuls and reductions of i32 by one thread for each element.
6. [x] M53: Tasks for programs that write kernels, given only a statement. None of the
   accepted kernels may be wrong. [An agent](agents.md#results) solved all 20, and none is wrong.

Not part of it: other GPU backends, a general programming language, and an export of proofs
for proof assistants.

## Later

These are ideas, not promises:

- Reference pages of the OCaml interface, made from its comments.
- GPU backends for other hardware. All shaders of tensor programs but those of
  [`Fast`](fast-matmul.md) come from the [kernel form](kernels.md#text-form-and-c-abi), so a
  backend has to translate that form and provide memory and launches.
