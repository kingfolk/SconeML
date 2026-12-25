#ifndef SCONEML_KERNEL_TERMS_H
#define SCONEML_KERNEL_TERMS_H
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <vector>
namespace sconeml::kernel::smt {
// Formulas about kernel values, shared as a graph. Operands precede their
// users.
using Term = uint32_t;
enum class Sort : uint8_t {
  Bool,
  Word,   // 32 bits, with the wrapping arithmetic of kernels
  Integer // exact, for conditions on a launch
};
enum class TermOp : uint8_t {
  Constant,
  Symbol,
  Function, // of equal results for equal operands, otherwise unknown
  Add,      // Word; division by zero gives zero
  Subtract,
  Multiply,
  Divide,
  Remainder,
  And,
  Or,
  Xor,
  ShiftLeft, // by less than 32
  ShiftRight,
  ShiftRightSigned,
  Less, // Bool of two words, as the next two
  LessSigned,
  Equal,
  Not, // Bool
  Both,
  Either,
  If,       // Word or Integer
  Unsigned, // Integer of a word, as the next one
  Signed,
  IntegerAdd,
  IntegerSubtract,
  IntegerMultiply,
  IntegerDivide, // toward zero, and by zero gives zero
  IntegerRemainder,
  IntegerLess, // Bool
  IntegerEqual
};
struct TermNode {
  TermOp op;
  Sort sort;
  uint64_t value = 0; // of a constant
  std::string name{}; // of a function
  std::vector<Term> operands{};
  // Words lie between low and high. Integers have at most `bits` bits, and are
  // not negative if low is 0.
  uint64_t low = 0, high = 0xffffffff;
  uint32_t bits = 0;
};
class Terms {
public:
  static constexpr uint64_t WordMax = 0xffffffff;
  const TermNode &operator[](Term t) const { return nodes[t]; }
  size_t size() const { return nodes.size(); }

  Term boolean(bool);
  Term word(uint32_t);
  Term symbol(uint64_t low = 0, uint64_t high = WordMax);
  Term condition(); // an unknown Bool
  Term function(const std::string &name, std::vector<Term>, Sort = Sort::Word,
                uint64_t high = WordMax);

  Term add(Term, Term);
  Term subtract(Term, Term);
  Term multiply(Term, Term);
  Term divide(Term, Term);
  Term remainder(Term, Term);
  Term bitAnd(Term, Term);
  Term bitOr(Term, Term);
  Term bitXor(Term, Term);
  Term shiftLeft(Term, Term); // the count is taken modulo 32
  Term shiftRight(Term, Term);
  Term shiftRightSigned(Term, Term);
  Term divideSigned(Term, Term);
  Term remainderSigned(Term, Term);

  Term less(Term, Term);
  Term lessSigned(Term, Term);
  Term equal(Term, Term); // of any sort
  Term negate(Term);
  Term both(Term, Term);
  Term either(Term, Term);
  Term choose(Term condition, Term, Term); // of any sort

  // The term with other terms in place of some of its symbols.
  Term replace(Term, const std::map<Term, Term> &symbols);

  Term integer(int64_t);
  Term toInteger(Term word, bool isSigned = false);
  Term integerOperation(TermOp, Term, Term);

private:
  using Key =
      std::tuple<TermOp, Sort, uint64_t, std::string, std::vector<Term>>;
  std::vector<TermNode> nodes;
  std::map<Key, Term> known;
  Term make(TermNode);
  Term rebuild(const TermNode &, const std::vector<Term> &operands);
  bool constant(Term t) const { return nodes[t].op == TermOp::Constant; }
};

// Linear replaces products of two unknowns, and other operations beyond linear
// integer arithmetic, by unknowns that satisfy valid facts. Unsatisfiable there
// is unsatisfiable, and solvers decide it fast. Bits is exact but for
// functions.
enum class Encoding { Linear, Bits };
// SMT-LIB definitions of terms, with what holds for every value of the
// unknowns.
class Script {
public:
  // Defines everything that the roots use.
  Script(const Terms &, Encoding, std::span<const Term> roots);
  const std::string &text() const { return out; }
  std::string name(Term) const;
  bool defines(Term t) const { return t < used.size() && used[t]; }

private:
  struct Product {
    std::string name, a, b; // of the factors
  };
  const Terms &terms;
  Encoding encoding;
  std::vector<bool> used;
  std::string out;
  std::vector<Product> products;
  std::map<std::string, bool> declared;
  std::map<std::pair<Term, Term>, std::string> known; // products and quotients
  size_t unknowns = 0;

  void define(Term);
  void check(const std::string &fact);
  std::string unknown(const std::string &low, const std::string &high);
  std::string linear(Term);
  std::string bits(Term);
  std::string call(const TermNode &);
  std::string product(Term, Term);
  std::string quotient(Term, Term);
  std::string extended(Term, uint32_t width) const;
  Term factor(Term) const;
  bool negative(Term) const;
  void compareProducts();
};
} // namespace sconeml::kernel::smt
#endif
