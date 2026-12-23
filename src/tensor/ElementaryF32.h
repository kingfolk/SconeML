#ifndef SCONEML_ELEMENTARY_F32_H
#define SCONEML_ELEMENTARY_F32_H
#include <bit>
#include <cmath>
#include <cstdint>
// The host build of the functions that Metal kernels embed as source.
#pragma STDC FP_CONTRACT OFF
namespace sconeml::tensor::elementary {
using uint = uint32_t;
using std::fma;
using std::sqrt;
inline uint elementary_bits(float x) { return std::bit_cast<uint>(x); }
inline float elementary_float(uint x) { return std::bit_cast<float>(x); }
#include "src/tensor/ElementaryF32.inc"
} // namespace sconeml::tensor::elementary
#endif
