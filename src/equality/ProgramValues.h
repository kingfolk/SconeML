#ifndef SCONEML_EQUALITY_PROGRAM_VALUES_H
#define SCONEML_EQUALITY_PROGRAM_VALUES_H
#include "src/kernel/KernelValues.h"
#include "src/tensor/TensorProgram.h"
#include <span>
#include <stdexcept>
#include <vector>
namespace sconeml::equality {
// A program whose results have no fixed expression, such as one that gathers
// with indices that are not constant.
struct UnsupportedProgram : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// The elements of all results of a tensor program as values of its inputs, with
// one entry for each result and argument. These are the definitions of the
// operations written as plain loops. They share no code with the backends, so
// that an error in one of them does not hide in the other. F16 elements are the
// lower halves of words.
std::vector<std::vector<kernel::ValueId>>
programValues(const tensor::TensorProgram &, kernel::Values &,
              std::span<const std::vector<kernel::ValueId>> arguments);

// The greatest or least f32 or f16 number of a reduction has the greatest or
// least key, which is an I32. A NaN has a key beyond all others.
kernel::ValueId orderKey(kernel::Values &, kernel::Element, kernel::ValueId,
                         bool maximum);
kernel::ValueId fromOrderKey(kernel::Values &, kernel::Element,
                             kernel::ValueId key, bool maximum);
} // namespace sconeml::equality
#endif
