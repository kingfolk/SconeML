# Public tensor graph construction

`TensorProgramBuilder` and `buildTensorProgram` in
[`TensorProgram.h`](../src/tensor/TensorProgram.h) create the same immutable graph
as `prepareTensorProgram(source, signature, dtype)`, without parsing source text.
They use the existing CPU, materialized Metal, resident and optimized execution
paths. Graph preparation does not compile target code or access a device.

## Incremental construction

```cpp
#include "src/tensor/TensorProgramExecution.h"
#include <array>
using namespace sconeml::tensor;
std::array<ShapedTensorArgumentSpec, 3> signature{{
    {"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
TensorProgramBuilder builder(signature, TensorDType::F32);
auto product = builder.binary(TensorOp::Matmul, builder.input(0), builder.input(1));
auto biased = builder.binary(TensorOp::Add, product, builder.input(2));
auto program = builder.build(builder.sum(biased, 1));
// executeTensorProgramF32CPU(program, arguments), or planTensorProgramResident(...)
```

The builder owns its signature and creates one input node per signature entry.
`input(i)` returns that node's ID. `binary` supports Add, Subtract, Multiply and
Matmul; `sum` accepts an optional axis. Both infer output shapes through the
same semantic rules as the verifier. IDs are local to a builder: do not pass IDs
from other builders. A numerically in-range ID from another graph cannot be
distinguished from a local ID by this size_t-based API.

`constantBits(bits)` creates a scalar. I32 accepts every 32-bit pattern and
arithmetic wraps. F32 accepts finite normal binary32 values and signed zero;
subnormals, infinities and NaNs are rejected. A frontend must round decimal
literals to binary32 RNE and apply signed FTZ before supplying bits. Arbitrary
f32 input tensor bits remain supported under the existing execution contract.

`gradients(scalar, nodes)` adds the [derivatives](gradients.md) of a value of one
element by other nodes and returns their IDs.

Failed additions leave the builder unchanged. `build(result)` validates and
copies the entire graph into a new owning snapshot; it does not consume or reset
the builder. Later additions and destruction of the builder/signature cannot
change an existing program. Sharing, node order, unused work and materialization
boundaries are preserved. No folding, pruning, fusion or reassociation occurs.

## Graph import and verification

Frontends that already have a graph can use:

```cpp
verifyTensorProgram(signature, nodes, result, TensorDType::F32);
auto program = buildTensorProgram(signature, nodes, result, TensorDType::F32);
verifyTensorProgram(program);
```

Overloads take a span of several results.

The standalone verifier accepts spans of untrusted graph metadata; the factory
verifies before copying. Both throw `std::invalid_argument` on invalid metadata.
Node diagnostics include the node index. No partial program is returned.

The contract is:

- Known I32/F32/F16 dtypes, equal for the operands of a node except indices and
  casts ([element types](element-types.md)); rank 0 to 8 dense row-major shapes with the
  existing checked u32 indexing, byte and capacity ranges.
- At most 1024 inputs and 16384 nodes, with at least one node, and 1 to 1024 valid
  result IDs.
  Every input name/shape/storage count is checked, even when unused. Names retain
  the existing identifier/keyword restrictions.
- Every node uses a known operation and the exact operand arity. Operand IDs
  must refer to earlier nodes; forward references, cycles and out-of-range IDs
  fail before dereferencing those IDs.
- Each declared input has exactly one Input node with matching shape. Imported
  input nodes need not appear first or in signature order. The node's `input`
  field indexes the signature, independently of its node ID.
- All result shapes are checked against shared inference. Broadcasting includes
  scalars and zero-with-singleton dimensions. Sum requires rank 1 to 8, a valid
  optional axis and bounded padded scratch. Matmul requires f32 operands of rank
  2 to 8 with matching contracting dimensions, broadcastable leading axes and
  bounded output. A reshape keeps the element count.
- Constant nodes are scalar and follow the bit contract above. `axis` is absent
  except on reductions and [movement](movement-and-results.md#representation).
  `literal` is zero except on Constant, Slice (its first index) and Transpose (its
  [packed permutation](shapes-and-views.md#representation)), and `input` is zero
  except on Input. Input, Constant and Range have no operands; reductions, Slice,
  Broadcast, Transpose and Reshape have one, Select three, Concatenate 1 to 8, the
  others two.
- All nodes are checked, including work after the selected result or work not
  reachable from it. A result need not be the final node. The existing strict
  evaluation behavior is preserved.

The source parser now only handles grammar, lexical name resolution, decimal
conversion and the 1 MiB/128 nesting source limits. It constructs through the
same builder and whole-graph verifier. Those source limits do not apply to graph
import, which is bounded by its signature and node limits.

The verifier is implemented in `TensorProgramVerifier.cpp`; the builder and
checked factory in `TensorProgramBuilder.cpp`. Shape inference reuses the
existing sum/matmul planning contracts. Target-specific device/pipeline resource
checks remain at export and execution time; graph verification does not promise
that every hardware target can execute the graph.

## Validation

`tensor_program_builder_contracts` exercises malformed metadata, source/builder
equivalence, snapshot ownership, CPU results and device-free Metal planning.
Its optional `--require-metal` mode requires actual resident and optimized
Metal execution. The independent `examples/consumer` also builds and executes
an i32 graph through the public API. `tools/validate.sh build --require-metal`
includes the new strict device check alongside the existing regression suite.

Local acceptance with LLVM/MLIR 22.1.8 and Apple M1: all 71 CTest entries passed;
the complete strict source suite passed 1,955 runs with zero skips/failures.
The full strict validation script also passed existing compiled-matmul, buffer,
resident, optimized, API and CLI acceptance, and the new builder/import real
Metal checks. The independent C++ consumer configured, built and executed the
source and builder paths with the expected scalar result 9.

This is a C++ source API, not a stable binary ABI or an OCaml PPX. See the
[roadmap](roadmap.md) for the next frontend/runtime boundaries.
