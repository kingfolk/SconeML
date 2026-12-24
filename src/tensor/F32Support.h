#ifndef SCONEML_F32_SUPPORT_H
#define SCONEML_F32_SUPPORT_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/OperationSupport.h"
#include "src/tensor/ScalarProgram.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include <stdexcept>
#include <unordered_map>

namespace sconeml::tensor {
inline llvm::APFloat parseF32Literal(llvm::StringRef text) {
  llvm::APFloat value(llvm::APFloat::IEEEsingle());
  auto status =
      value.convertFromString(text, llvm::APFloat::rmNearestTiesToEven);
  if (!status) {
    llvm::consumeError(status.takeError());
    throw std::invalid_argument("invalid f32 literal");
  }
  if (!value.isFinite())
    throw std::invalid_argument("f32 literal outside finite binary32 range");
  if (value.isDenormal())
    value = llvm::APFloat::getZero(value.getSemantics(), value.isNegative());
  return value;
}

// Integer bit tests keep signed FTZ independent of the host FP environment and
// Metal's permitted denormal behavior. Each sequence is verified before
// lowering.
inline mlir::Value flushF32(mlir::OpBuilder &b, mlir::Location loc,
                            mlir::Value value) {
  auto c = [&](int32_t n) {
    return mlir::arith::ConstantIntOp::create(b, loc, n, 32).getResult();
  };
  auto magnitudeMask = c(0x7fffffff);
  auto minNormal = c(0x00800000);
  auto signMask = c(static_cast<int32_t>(0x80000000u));
  auto bits = mlir::arith::BitcastOp::create(b, loc, b.getI32Type(), value);
  auto magnitude = mlir::arith::AndIOp::create(b, loc, bits, magnitudeMask);
  auto tiny = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::ult, magnitude, minNormal);
  auto sign = mlir::arith::AndIOp::create(b, loc, bits, signMask);
  auto selected = mlir::arith::SelectOp::create(b, loc, tiny, sign, bits);
  return mlir::arith::BitcastOp::create(b, loc, b.getF32Type(), selected);
}

// Metal detects multiplication underflow before rounding. In particular,
// minNormal * nextDown(1) flushes although RNE alone would give minNormal.
// Normal significands are exact 24-bit integers. Their 48-bit product is tiny
// iff E1+E2 < 127, or E1+E2 == 127 and M1*M2 < 2^47.
inline mlir::Value flushF32Product(mlir::OpBuilder &b, mlir::Location loc,
                                   mlir::Value raw, mlir::Value left,
                                   mlir::Value right) {
  auto c32 = [&](uint32_t n) {
    return mlir::arith::ConstantIntOp::create(b, loc, n, 32).getResult();
  };
  auto bits = [&](mlir::Value v) {
    return mlir::arith::BitcastOp::create(b, loc, b.getI32Type(), v)
        .getResult();
  };
  auto exponentMask = c32(0x7f800000), shift = c32(23),
       sigMask = c32(0x007fffff), implicit = c32(0x00800000),
       boundary = c32(127), signMask = c32(0x80000000u);
  auto a = bits(left), d = bits(right);
  auto exponent = [&](mlir::Value v) {
    auto masked = mlir::arith::AndIOp::create(b, loc, v, exponentMask);
    return mlir::arith::ShRUIOp::create(b, loc, masked, shift).getResult();
  };
  auto ea = exponent(a), eb = exponent(d);
  auto sum = mlir::arith::AddIOp::create(b, loc, ea, eb);
  auto below = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::ult, sum, boundary);
  auto equal = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::eq, sum, boundary);
  auto significand = [&](mlir::Value v) {
    auto masked = mlir::arith::AndIOp::create(b, loc, v, sigMask);
    auto sig = mlir::arith::OrIOp::create(b, loc, masked, implicit);
    return mlir::arith::ExtUIOp::create(b, loc, b.getI64Type(), sig)
        .getResult();
  };
  auto ma = significand(a), mb = significand(d);
  auto product = mlir::arith::MulIOp::create(b, loc, ma, mb);
  auto limit = mlir::arith::ConstantIntOp::create(b, loc, 1LL << 47, 64);
  auto small = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::ult, product, limit);
  auto edge = mlir::arith::AndIOp::create(b, loc, equal, small);
  auto tiny = mlir::arith::OrIOp::create(b, loc, below, edge);
  auto resultBits = bits(raw);
  auto sign = mlir::arith::AndIOp::create(b, loc, resultBits, signMask);
  auto selected = mlir::arith::SelectOp::create(b, loc, tiny, sign, resultBits);
  return mlir::arith::BitcastOp::create(b, loc, b.getF32Type(), selected);
}

// A quotient can also round up to minNormal from below, because subnormal
// precision is one bit shorter there. It was tiny exactly when the rounded
// magnitude is below minNormal, or equal to it with |left| < |right| * 2^-126.
// Near that boundary the scaling only lowers the exponent field of |right|.
inline mlir::Value flushF32Quotient(mlir::OpBuilder &b, mlir::Location loc,
                                    mlir::Value raw, mlir::Value left,
                                    mlir::Value right) {
  namespace arith = mlir::arith;
  auto c = [&](uint32_t n) -> mlir::Value {
    return arith::ConstantIntOp::create(b, loc, int32_t(n), 32);
  };
  auto mask = c(0x7fffffff), minNormal = c(0x00800000), signMask = c(1u << 31),
       scale = c(126u << 23);
  auto bits = [&](mlir::Value v) -> mlir::Value {
    return arith::BitcastOp::create(b, loc, b.getI32Type(), v);
  };
  auto magnitude = [&](mlir::Value v) -> mlir::Value {
    return arith::AndIOp::create(b, loc, v, mask);
  };
  auto compare = [&](arith::CmpIPredicate p, mlir::Value l,
                     mlir::Value r) -> mlir::Value {
    return arith::CmpIOp::create(b, loc, p, l, r);
  };
  auto rawBits = bits(raw);
  auto result = magnitude(rawBits);
  auto below = compare(arith::CmpIPredicate::ult, result, minNormal);
  auto edge = compare(arith::CmpIPredicate::eq, result, minNormal);
  auto l = magnitude(bits(left)), r = magnitude(bits(right));
  mlir::Value scaled = arith::SubIOp::create(b, loc, r, scale);
  auto less = compare(arith::CmpIPredicate::slt, l, scaled);
  mlir::Value roundedUp = arith::AndIOp::create(b, loc, edge, less);
  mlir::Value tiny = arith::OrIOp::create(b, loc, below, roundedUp);
  mlir::Value sign = arith::AndIOp::create(b, loc, rawBits, signMask);
  mlir::Value selected = arith::SelectOp::create(b, loc, tiny, sign, rawBits);
  return arith::BitcastOp::create(b, loc, b.getF32Type(), selected);
}

// Canonical expansion of the remaining elementwise operations over normalized
// operands. Results are normalized. Select additionally takes +0 as operand 1:
// (condition, zero, if-nonzero, if-zero).
inline mlir::Value emitF32Operation(mlir::OpBuilder &b, mlir::Location loc,
                                    ScalarOp op, mlir::ValueRange x) {
  namespace arith = mlir::arith;
  auto compare = [&](arith::CmpFPredicate predicate, mlir::Value l,
                     mlir::Value r) -> mlir::Value {
    return arith::CmpFOp::create(b, loc, predicate, l, r);
  };
  auto select = [&](mlir::Value c, mlir::Value t,
                    mlir::Value f) -> mlir::Value {
    return arith::SelectOp::create(b, loc, c, t, f);
  };
  auto bits = [&](mlir::Value v) -> mlir::Value {
    return arith::BitcastOp::create(b, loc, b.getI32Type(), v);
  };
  auto number = [&](float v) -> mlir::Value {
    return arith::ConstantOp::create(b, loc, b.getF32FloatAttr(v));
  };
  switch (op) {
  case ScalarOp::Divide:
    return flushF32Quotient(b, loc, arith::DivFOp::create(b, loc, x[0], x[1]),
                            x[0], x[1]);
  case ScalarOp::Less:
  case ScalarOp::Equal: {
    auto c = compare(op == ScalarOp::Less ? arith::CmpFPredicate::OLT
                                          : arith::CmpFPredicate::OEQ,
                     x[0], x[1]);
    auto one = number(1), zero = number(0);
    return select(c, one, zero);
  }
  case ScalarOp::Minimum:
  case ScalarOp::Maximum: {
    // Neither strict comparison holds for equal, signed-zero or NaN pairs.
    // OR of the bits is then the value itself, -0 or a NaN respectively.
    // Maximum does the same on negated operands.
    const bool maximum = op == ScalarOp::Maximum;
    auto predicate =
        maximum ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT;
    auto first = compare(predicate, x[0], x[1]);
    auto second = compare(predicate, x[1], x[0]);
    auto l = bits(x[0]), r = bits(x[1]);
    mlir::Value tie;
    if (maximum) {
      mlir::Value sign =
          arith::ConstantIntOp::create(b, loc, int32_t(0x80000000u), 32);
      mlir::Value nl = arith::XOrIOp::create(b, loc, l, sign),
                  nr = arith::XOrIOp::create(b, loc, r, sign);
      mlir::Value both = arith::OrIOp::create(b, loc, nl, nr);
      tie = arith::XOrIOp::create(b, loc, both, sign);
    } else
      tie = arith::OrIOp::create(b, loc, l, r);
    return arith::BitcastOp::create(b, loc, b.getF32Type(),
                                    select(first, l, select(second, r, tie)));
  }
  case ScalarOp::Select:
    return select(compare(arith::CmpFPredicate::UNE, x[0], x[1]), x[2], x[3]);
  // Both targets replace these by the functions in ElementaryF32.inc.
  case ScalarOp::SquareRoot:
    return mlir::math::SqrtOp::create(b, loc, x[0]);
  case ScalarOp::Exponential:
    return mlir::math::ExpOp::create(b, loc, x[0]);
  case ScalarOp::Logarithm:
    return mlir::math::LogOp::create(b, loc, x[0]);
  case ScalarOp::HyperbolicTangent:
    return mlir::math::TanhOp::create(b, loc, x[0]);
  default:
    throw std::logic_error("no canonical f32 expansion for operation");
  }
}

// Name of the function that implements an elementary operation, or empty.
inline llvm::StringRef elementaryF32Function(mlir::Operation *op) {
  if (mlir::isa<mlir::math::SqrtOp>(op))
    return "elementary_sqrt";
  if (mlir::isa<mlir::math::ExpOp>(op))
    return "elementary_exp";
  if (mlir::isa<mlir::math::LogOp>(op))
    return "elementary_log";
  if (mlir::isa<mlir::math::TanhOp>(op))
    return "elementary_tanh";
  return {};
}

// Match a complete canonical expansion against a scratch block. No real IR is
// mutated, including use lists. This rejects changed masks, captures, missing
// normalization, flags, and alternate integer/index computations. The cursor
// advances only on success.
template <class Emit>
mlir::Value matchF32Pattern(mlir::Block::iterator &cursor,
                            mlir::Block::iterator end, mlir::ValueRange actual,
                            Emit emit) {
  mlir::Block pattern;
  mlir::OpBuilder b(actual.front().getContext());
  auto loc = b.getUnknownLoc();
  llvm::DenseMap<mlir::Value, mlir::Value> mapping;
  for (auto value : actual)
    mapping[pattern.addArgument(b.getF32Type(), loc)] = value;
  b.setInsertionPointToEnd(&pattern);
  mlir::Value result = emit(b, loc, mlir::ValueRange(pattern.getArguments()));
  auto position = cursor;
  for (auto &expected : pattern) {
    if (position == end)
      return {};
    auto *candidate = &*position++;
    if (!mlir::OperationEquivalence::isEquivalentTo(
            &expected, candidate,
            [&](mlir::Value a, mlir::Value d) {
              return mlir::success(mapping.lookup(a) == d);
            },
            [&](mlir::Value a, mlir::Value d) { mapping[a] = d; },
            mlir::OperationEquivalence::IgnoreLocations))
      return {};
  }
  cursor = position;
  return mapping.lookup(result);
}
inline mlir::Value matchF32Normalization(mlir::Block::iterator &cursor,
                                         mlir::Block::iterator end,
                                         mlir::Value raw, mlir::Value left = {},
                                         mlir::Value right = {}) {
  if (left)
    return matchF32Pattern(cursor, end, {raw, left, right},
                           [](auto &b, auto loc, mlir::ValueRange x) {
                             return flushF32Product(b, loc, x[0], x[1], x[2]);
                           });
  return matchF32Pattern(cursor, end, raw,
                         [](auto &b, auto loc, mlir::ValueRange x) {
                           return flushF32(b, loc, x[0]);
                         });
}
// Recognize the expansion starting at the cursor. Its first operation fixes the
// operands; Select reads its branches from the second.
inline mlir::Value matchF32Operation(mlir::Block::iterator &cursor,
                                     mlir::Block::iterator end,
                                     const llvm::DenseSet<mlir::Value> &known) {
  auto *first = &*cursor;
  if (!mlir::isa<mlir::arith::DivFOp, mlir::arith::CmpFOp>(first))
    return {};
  llvm::SmallVector<mlir::Value> operands(first->getOperands());
  auto attempt = [&](ScalarOp op) {
    if (!llvm::all_of(operands,
                      [&](mlir::Value v) { return known.contains(v); }))
      return mlir::Value{};
    return matchF32Pattern(cursor, end, operands,
                           [op](auto &b, auto loc, mlir::ValueRange x) {
                             return emitF32Operation(b, loc, op, x);
                           });
  };
  auto comparison = mlir::dyn_cast<mlir::arith::CmpFOp>(first);
  if (!comparison)
    return attempt(ScalarOp::Divide);
  switch (comparison.getPredicate()) {
  case mlir::arith::CmpFPredicate::OEQ:
    return attempt(ScalarOp::Equal);
  case mlir::arith::CmpFPredicate::OGT:
    return attempt(ScalarOp::Maximum);
  case mlir::arith::CmpFPredicate::OLT: {
    auto value = attempt(ScalarOp::Less);
    return value ? value : attempt(ScalarOp::Minimum);
  }
  case mlir::arith::CmpFPredicate::UNE: {
    auto next = std::next(cursor);
    auto select = next == end ? mlir::arith::SelectOp()
                              : mlir::dyn_cast<mlir::arith::SelectOp>(&*next);
    if (!select)
      return {};
    operands.push_back(select.getTrueValue());
    operands.push_back(select.getFalseValue());
    return attempt(ScalarOp::Select);
  }
  default:
    return {};
  }
}

// Conversions of mixed maps, which only run on Metal. F16 values are computed
// as F32 values and rounded by truncf. The exporter gives fptosi the semantics
// of ScalarOp::Cast; MLIR leaves numbers outside i32 undefined.
inline bool isMixedConversion(mlir::Operation *op) {
  return mlir::isa<mlir::arith::TruncFOp, mlir::arith::ExtFOp,
                   mlir::arith::SIToFPOp, mlir::arith::FPToSIOp>(op);
}
bool isI32ScalarOperation(mlir::Operation &);

// Every scalar value is normalized, and no fast-math or foreign operand is
// accepted. The same verifier protects CPU lowering and Metal export. Mixed
// maps also have i32 and f16 inputs, conversions and wrapping i32 arithmetic.
inline bool validateF32Scalars(mlir::Block::iterator cursor,
                               mlir::Block::iterator end,
                               mlir::ValueRange inputs, mlir::Value output,
                               bool mixed = false) {
  llvm::DenseSet<mlir::Value> values, halves, integers;
  for (auto input : inputs) {
    if (mixed && !input.getType().isF32()) {
      if (!input.getType().isF16() && !input.getType().isSignlessInteger(32))
        return false;
      (input.getType().isF16() ? halves : integers).insert(input);
      continue;
    }
    auto value = matchF32Normalization(cursor, end, input);
    if (!value)
      return false;
    values.insert(value);
  }
  while (cursor != end) {
    if (auto value = matchF32Operation(cursor, end, values)) {
      values.insert(value);
      continue;
    }
    auto *op = &*cursor++;
    if (mixed && isMixedConversion(op)) {
      const auto from = op->getOperand(0);
      const auto to = op->getResult(0);
      const auto type = to.getType();
      if (mlir::isa<mlir::arith::TruncFOp>(op)) {
        auto truncate = mlir::cast<mlir::arith::TruncFOp>(op);
        if (!values.contains(from) || !type.isF16() ||
            truncate.getRoundingmode() || truncate.getFastmath())
          return false;
        halves.insert(to);
      } else if (mlir::isa<mlir::arith::FPToSIOp>(op)) {
        if (!values.contains(from) || !type.isSignlessInteger(32))
          return false;
        integers.insert(to);
      } else {
        auto extend = mlir::dyn_cast<mlir::arith::ExtFOp>(op);
        if (!(extend ? halves : integers).contains(from) || !type.isF32() ||
            (extend && extend.getFastmath()))
          return false;
        values.insert(to);
      }
      continue;
    }
    if (mixed && isI32ScalarOperation(*op)) {
      if (!llvm::all_of(op->getOperands(),
                        [&](mlir::Value v) { return integers.contains(v); }))
        return false;
      if (auto flags =
              mlir::dyn_cast<mlir::arith::ArithIntegerOverflowFlagsInterface>(
                  op);
          flags && (flags.hasNoSignedWrap() || flags.hasNoUnsignedWrap()))
        return false;
      integers.insert(op->getResult(0));
      continue;
    }
    if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(op)) {
      auto attr = mlir::dyn_cast<mlir::FloatAttr>(c.getValue());
      if (!attr || !c.getType().isF32() || !attr.getValue().isFinite() ||
          attr.getValue().isDenormal())
        return false;
      values.insert(c.getResult());
      continue;
    }
    if (!elementaryF32Function(op).empty()) {
      auto flags = mlir::cast<mlir::arith::ArithFastMathInterface>(op);
      if (!op->getResult(0).getType().isF32() ||
          !values.contains(op->getOperand(0)) ||
          flags.getFastMathFlagsAttr().getValue() !=
              mlir::arith::FastMathFlags::none)
        return false;
      values.insert(op->getResult(0)); // normalized by definition
      continue;
    }
    if (!mlir::isa<mlir::arith::AddFOp, mlir::arith::SubFOp,
                   mlir::arith::MulFOp>(op) ||
        op->getNumOperands() != 2 || op->getNumResults() != 1 ||
        !op->getResult(0).getType().isF32() ||
        !values.contains(op->getOperand(0)) ||
        !values.contains(op->getOperand(1)))
      return false;
    auto flags = mlir::cast<mlir::arith::ArithFastMathInterface>(op);
    if (flags.getFastMathFlagsAttr().getValue() !=
        mlir::arith::FastMathFlags::none)
      return false;
    auto value =
        mlir::isa<mlir::arith::MulFOp>(op)
            ? matchF32Normalization(cursor, end, op->getResult(0),
                                    op->getOperand(0), op->getOperand(1))
            : matchF32Normalization(cursor, end, op->getResult(0));
    if (!value)
      return false;
    values.insert(value);
  }
  return values.contains(output) || halves.contains(output) ||
         integers.contains(output);
}
} // namespace sconeml::tensor
#endif
