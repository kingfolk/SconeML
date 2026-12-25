# History

SconeML grew in numbered milestones. These pages record what each of them did and how it was
checked at the time.

**They are not updated.** Their limits, numbers of tests, commands and speeds are those of the
version they describe. What holds today is in the [guides](../README.md), and what changed for
users in the [changelog](../../CHANGELOG.md).

[Milestones M15 to M46](milestones.md) are on one page. Each earlier milestone has a record of
its own:

| Milestone | Subject | Record |
| --- | --- | --- |
| M1 | the first tensor maps on the CPU and Metal | [M1](m1-acceptance.md) |
| M2 | external and several inputs | [M2](m2-acceptance.md) |
| M3 | shapes and broadcasting | [M3](m3-acceptance.md), and its steps [A: equal shapes on the CPU](m3-a-acceptance.md), [B: broadcasting on the CPU](m3-b-acceptance.md), [C: equal shapes on Metal](m3-c-acceptance.md), [D: broadcasting on Metal](m3-d-acceptance.md), [T: several cases in a test file](m3-t-acceptance.md) |
| M4 | f32 with defined rounding | [M4](m4-acceptance.md), and its steps [A: CPU](m4-a-acceptance.md), [B: Metal](m4-b-acceptance.md) |
| M5 | sums in a fixed tree | [M5](m5-acceptance.md), and its steps [A: CPU](m5-a-acceptance.md), [B: Metal](m5-b-acceptance.md), [C: sums of maps](m5-c-acceptance.md) |
| M6 | sums of maps that stay on the device | [M6](m6-acceptance.md) |
| M7 | products of f32 matrices | [M7](m7-acceptance.md) |
| M8 | compiled products | [M8](m8-acceptance.md) |
| M9 | reuse of device buffers | [M9](m9-acceptance.md) |
| M10 | the tiled matmul kernel | [M10](m10-acceptance.md) |
| M11 | tensor programs of several operations | [M11](m11-acceptance.md) |
| M12 | programs that stay on the device | [M12](m12-acceptance.md) |
| M13 | fusion and reuse of temporary buffers | [M13](m13-acceptance.md) |
| M14 | the command line tool and the common C++ interface | [M14](m14-acceptance.md) |

The raw measurements are in [`docs/benchmarks`](../benchmarks), named by milestone.
