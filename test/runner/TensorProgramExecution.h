#ifndef SCONEML_TEST_TENSOR_PROGRAM_EXECUTION_H
#define SCONEML_TEST_TENSOR_PROGRAM_EXECUTION_H
#include "test/runner/Pipelines.h"
namespace sconeml::test {
Output executeTensorProgram(const TestCase &, const Run &, Output &, bool);
}
#endif
