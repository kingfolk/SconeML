#ifndef SCONEML_MATMUL_EXECUTION_H
#define SCONEML_MATMUL_EXECUTION_H
#include "test/runner/Pipelines.h"
namespace sconeml::test {
Output executeMatmul(const TestCase &, const Run &, Output &,
                     bool disableMetal);
}
#endif
