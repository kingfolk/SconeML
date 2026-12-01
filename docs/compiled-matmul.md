# Reusable f32 matmul compilation

M8 adds explicit compiled objects for M7 rank-2 dense f32 matmul. The numerical
profile remains `f32-matmul-korder-ftz`: ascending-k accumulation, separate
multiplication/addition, signed input/product FTZ and positive-zero accumulator
normalization. See [the numerical contract](matmul-execution.md). Other map/sum
APIs remain one-shot.

## CPU object

```cpp
#include "src/tensor/Matmul.h"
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
