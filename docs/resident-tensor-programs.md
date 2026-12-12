# Resident tensor execution plans

`planTensorProgramResident(program, kernel, maxBufferBytes, maxTotalBytes)`
prepares an immutable per-call buffer/dependency plan from M11's typed graph.
It reuses the same canonical Metal stage exports. Planning executes no target
code, creates no native buffers and compiles no Metal pipelines. Actual
execution is introduced in the next layer.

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
