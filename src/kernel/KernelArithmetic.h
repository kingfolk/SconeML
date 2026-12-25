#ifndef SCONEML_KERNEL_ARITHMETIC_H
#define SCONEML_KERNEL_ARITHMETIC_H
#include "src/kernel/KernelProgram.h"
#include <bit>
namespace sconeml::kernel::arithmetic {
// The operations of kernels on the host, from bits to bits. f16 numbers are the
// lower half of a word, and a Bool is 0 or 1.
inline float number(uint32_t bits) { return std::bit_cast<float>(bits); }
inline uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }
uint32_t halfBits(double value); // rounded
// An f16 or f32 value, exactly.
float real(Element, uint32_t bits);
bool less(Element, uint32_t, uint32_t);
// One component of an operation on the operands' components. `from` is the type
// of the operands and `to` that of the result.
uint32_t apply(Op, Element from, Element to, uint32_t a, uint32_t b,
               uint32_t c);
} // namespace sconeml::kernel::arithmetic
#endif
