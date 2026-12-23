# Resident tensor execution plans

`planTensorProgramResident(program, kernel, maxBufferBytes, maxTotalBytes)`
prepares an immutable per-call buffer/dependency plan from M11's typed graph.
It reuses the same canonical Metal stage exports. Planning executes no target
code, creates no native buffers and compiles no Metal pipelines. The execution APIs below consume this plan.

Every map/matmul stage writes its graph value directly; consumers bind that
same value buffer, including repeated operands and multiple consumers. A sum
expands into its canonical tree dispatches, using explicit intermediate scratch
buffer IDs and a final graph-value output. Arithmetic boundaries, tree order and
matmul kernel selection remain unchanged; there is no fusion or storage aliasing.

The plan exposes needed buffers, element counts, dispatch/input/output IDs and
first/last use positions. Computed final results stay live through readback.
Unused declared inputs do not require device storage/uploads; all declared host
bindings still undergo M11 shape/name/storage validation. Every nonempty
computation executes, including unused let definitions. Buffers have distinct
owners for the whole synchronous call; lifetime metadata does not itself reuse
storage.

K=0 matmul and empty sum can produce nonempty zero tensors. The plan records
zero-initialization steps before real consumers instead of reading these
intermediates on the host. Entirely host-only identity graphs need no Metal
buffers or commands. Empty values never require zero-length native buffers.
Needed buffer bytes and their sum are checked with division/subtraction before
multiplication/addition. Exact synthetic per-buffer/total limits are testable
without allocating huge buffers; the executor must additionally enforce actual
device/pipeline thread, buffer and shared-memory bounds.

For x[2,3], w[3,4], b[4] and `sum(matmul(x,w)+b,axis=1)`, planning requests six
buffers totaling160 bytes and three compute steps. Expected input-only uploads
are88 bytes and final-only readback8 bytes; these are planning expectations,
not yet actual execution evidence. M11's measured materialized baseline is
152 uploaded /72 read-back bytes and three commands/dispatches.

## Synchronous resident Metal execution

`runTensorProgramF32ResidentGPU(source, arguments, kernel, statistics)` and
`runTensorProgramI32ResidentGPU` prepare and execute resident programs. Reuse the
immutable `TensorProgramResidentPlan` with `executeTensorProgram*ResidentGPU`
when source/export planning should be retained; native pipelines/buffers remain
per call. The existing materialized APIs remain available for comparison.

To also retain compiled libraries, pipelines, dispatch geometry and a command
queue, use the [M19 compiled session API](metal-sessions.md). Sessions
also keep device buffers between calls; the one-shot path does not.

Every actual pipeline compiles with safe/precise floating options and passes
its device/thread/shared-memory checks before native buffer allocation. Needed
inputs and scalar constants use shared upload buffers; intermediate values and
sum scratch are private buffers. Computed final output alone uses shared
readback storage. Separate serial encoders with tracked resources establish
producer/consumer dependencies within one command buffer, followed by one
synchronous completion wait. No host intermediate reads/uploads occur. Required
zero-producing identities are blit fills before consumers. The API performs no
fusion, numerical contraction or storage reuse.

Direct input/constant returns copy their original host bits after any strict
unused computations complete; they need no GPU readback. Completely host-only
identity programs use the existing validated identity path without accessing a
device. Otherwise unavailable Metal fails explicitly; there is no materialized,
CPU or alternate-kernel fallback. Each call validates the full name/shape/count
signature before target work. Outputs own storage, and inputs may be reordered,
aliased or rebound. Native resources stay owned until completion and release
on return/failure; calls do not retain borrowed input pointers.

Statistics report actual buffer creation/bytes, input+constant uploads, final
readback, commands/compute dispatches and zero-initialization blits. Constant
upload bytes are a subset of uploadedBytes, not extra. No buffers persist across
calls; stage compile/allocate/copy/encode/wait/readback observations are separate
from whole-call external timing. Wait includes GPU work. Counts represent
requested storage/host copies, not physical bus traffic, driver allocation or
RSS. Errors clear published call statistics; no rollback of submitted device
work is claimed. Physical OOM/device fault injection was not performed.

Real Apple M1 direct execution verifies the representative plan: **88 uploaded /
8 read-back bytes, one command, three compute dispatches, six allocations /
160 requested bytes**. M11's same program uses152/72 bytes and three commands.
Other direct cases cover input updates, owning results, both matmul kernels,
shared fan-out, multi-pass sum, i32 wrapping, direct leaves after strict unused
computations and zero-filled K=0 producers followed by real consumers. The
explicit resident-platform stub rejects all required work and supports host
identities; previous per-operator stub contracts remain independently tested.
