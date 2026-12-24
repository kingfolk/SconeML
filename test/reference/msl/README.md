# M3 complete shader expectations

These two MSL files are hand-authored expectations for the documented uint ABI,
SSA order, guarded flattened index, row/column division/remainder and singleton
zero index. Since M44 they, and `f32-add.msl`, show the kernel form of a map
(`MapKernel.cpp`) as the kernel exporter writes it with the sizes as constants. They are not captured or refreshed from compiler output.

`generate_m3.py` embeds them into self-contained source fixtures as complete
`text-equal` assertions. Numeric expectations still come from an independent
Python nested-loop oracle. When changing export intentionally, review the whole
shader contract and edit the golden explicitly, then regenerate source fixtures.
The read-only fixture check never writes a golden or runs the compiler.


`f32-add.msl` is a complete hand-authored M4 shader for `a + 0.5`. It checks
all float/integer bindings, SSA numbering, input/output signed-FTZ sequences,
constant bits and the bounds guard. `generate_m4.py` embeds it in a standalone
source fixture; it must never be refreshed from actual compiler output.

`sum-i32.msl` and `sum-f32.msl` are complete hand-authored reduction shaders,
including every binding, guard, scratch access, adjacent-pair step and uniform
barrier. Since M42 they show the kernel form of a reduction (`SumKernel.cpp`) as
the kernel exporter writes it. They are embedded in self-contained source
fixtures by `generate_sum.py` and must not be refreshed from backend output.

`matmul-korder.msl` is the complete hand-authored expectation for the baseline
rank-2 `[2,3] * [3,2]` matmul shader. Since M43 both matmul shaders show the kernel
form (`MatmulKernel.cpp`) as the kernel exporter writes it with the sizes as constants. Independent numerical expectations come
from `generate_matmul.py`, not this structural source expectation.

`matmul-tiled16.msl` is the full M10 hand-authored expectation for M=17,K=19,N=23.
It has the same arithmetic as the M7 shader and independently specifies
shared-memory loads, two unconditional barriers, real-term k bounds and guarded
stores. Production exports do not regenerate this golden. `generate_m10.py`
embeds it in a source fixture; separate rational binary32 expectations cover
cross-tile numerical behavior on CPU, baseline Metal and tiled Metal.
