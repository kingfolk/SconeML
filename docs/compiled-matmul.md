# Reusable f32 matmul compilation

> An early interface for a single product, which still works. New code should use
> [sessions](metal-sessions.md) of tensor programs.

Compiled objects keep the code of one rank-2 dense f32 matmul for many calls. The numerical
profile remains `f32-matmul-korder-ftz`: ascending-k accumulation, separate
multiplication/addition, signed input/product FTZ and positive-zero accumulator
normalization. See [the numerical contract](matmul-execution.md). Other map/sum
APIs remain one-shot.

## CPU object

```cpp
#include "src/tensor/Matmul.h"
#include <array>
using namespace sconeml::tensor;
std::array<ShapedTensorArgumentSpec, 2> signature{{
    {"a", 6, {2, 3}}, {"b", 12, {3, 4}}}};
auto compiled = compileMatmulF32CPU("matmul(a,b)", signature);
// a/b are caller-owned std::vector<float>, sizes 6/12.
std::array<ShapedTensorF32Argument, 2> args{{
    {"a", a, {2, 3}}, {"b", b, {3, 4}}}};
auto first = compiled.execute(args);
a[0] = 2; // same storage; if resized/reallocated, rebind args[0].values
// No parsing, lowering, JIT creation or symbol lookup on execution.
auto second = compiled.execute(args);
```

Compilation takes metadata only and owns copied names/shapes, the MLIR context,
lowered module, JIT and resolved entrypoint. It retains no borrowed source,
signature or input data. `llvmIR()` exposes a const reference valid until the
object is moved/destroyed. Compilation and each CPU execution require the host
rounding mode `FE_TONEAREST`, including empty specializations.

The object is move-only, with RAII release of native code before IR/context.
Move assignment releases the replaced object. Use/move/destruction must be
serialized by the caller. Operations on moved-from objects throw `logic_error`.
No process-wide or persistent application cache is introduced.

Execution matches the two bindings by name, allowing reordered bindings. Every
name, exact rank/shape, storage count and nonnull nonempty span must match the
compiled signature; invalid calls throw before native code runs and leave the
object reusable. f32 is enforced by the C++ argument type; i32 spans are not
accepted. Output is newly owned per call and survives object/input destruction;
input overlap is permitted. Borrowed input storage must remain valid until the
synchronous call returns.

M=0/N=0 and K=0 retain a validated signature without allocating a JIT. Execution
still validates all bindings; K=0 yields M*N positive zeros. Existing
`runMatmulF32CPU` compiles, executes and releases this object per invocation,
preserving one-shot behavior and optional LLVM dump output.

Direct contracts cover changed/rebound/overlapping inputs, source/signature
lifetime, binding reorder, shape/storage/name rejection, recovery, moves,
rounding mode, empty identities and repeated construction/destruction. The
existing independent M7 fixtures also exercise the one-shot adapter.

## Metal object

Include `src/tensor/MatmulGPU.h` and use `compileMatmulF32GPU(source, signature)`
with the same f32 metadata. Its `execute(args, options, &statistics)` accepts
per-call threadgroup widths; `metalSource()` returns a const reference under
the same lifetime rules as `llvmIR()`. The move-only object owns the validated
signature, canonical source, device, safe/precise compute pipeline and command
queue. These survive the compilation autorelease pool and are released with
the object. Compilation rejects unavailable Metal and propagates library,
function, pipeline and queue failures. No CPU fallback exists.

Execution performs signature validation and launch planning without source
reconstruction or compilation. Hardware thread/buffer limits are checked before
per-call buffer allocation. Each call creates/copies fresh shared input buffers,
allocates output, creates one command buffer/encoder, dispatches, waits, checks
completion and reads back into owned host output. Command resources survive until completion. The default `FreshPerCall` policy
releases device buffers before returning; optional `Reuse` retains exactly two
input buffers and one output buffer. No borrowed host values are retained
between calls. Use, move and
destruction must be serialized; asynchronous/concurrent execution is outside
the contract.

Empty output or K=0 compiles a validated host identity without device access,
including on the explicit stub. Execution validates names/shapes/storage and
width even for identities. A nonempty stub compilation fails explicitly.
An invalid invocation does not invalidate a compiled object; failed calls may
leave partial timing observations, reset at entry.

For retained execution `MetalExecutionStats::prepareMs` measures launch planning
only; compilation is timed separately by callers. For `runMatmulF32GPU` it also
includes the temporary object's compilation.

The [record of M8](history/m8-acceptance.md#separated-timing-evidence) measures separately the
compile time, first execution, repeated execution and one-shot calls.

## Optional device buffer reuse

```cpp
auto compiled = compileMatmulF32GPU(
    "matmul(a,b)", signature, MatmulBufferPolicy::Reuse);
```

`FreshPerCall` is the default. With `Reuse`, allocation is lazy: the first valid
nonempty execution allocates three exact-size shared buffers. Later executions
reuse those buffers, upload both current inputs again, dispatch once and copy
output into a new owning host vector. Retained storage is bounded by
`4*(M*K + K*N + M*N)` requested bytes per live nonempty object; allocator/driver
bookkeeping and per-call command/host-result resources are additional. Empty
and K=0 specializations allocate no device buffers under either policy.

Input/signature/launch validation happens before cache mutation. Rejected calls
preserve a valid cache. Allocation publishes a cache only after all buffers
succeed. An allocation/encode/completion failure releases cached buffers and
propagates the error; a subsequent call may retry with a fresh allocation.
Actual device faults can still recur. Move transfers ownership of the cache;
move assignment releases the previous owner, and destruction releases retained
buffers through ARC. Synchronous calls, moves and destruction must be serialized.
There is no shared/global pool, retained host pointer or asynchronous API.

`bufferAllocations`/`allocatedBytes` report new buffer creation requests for the
current invocation (three on first reuse, zero on warm reuse);
`retainedBufferBytes` reports the requested cache bytes after a successful call.
Stats are reset on entry and are not a persistent resource query after rejected
calls. Failed execution may contain partial observations. Full timing definitions
and measured limitations are in [matmul performance](matmul-performance.md).
