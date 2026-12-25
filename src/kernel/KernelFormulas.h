#ifndef SCONEML_KERNEL_FORMULAS_H
#define SCONEML_KERNEL_FORMULAS_H
#include "src/kernel/KernelProgram.h"
#include "src/kernel/KernelTerms.h"
#include <map>
#include <vector>
namespace sconeml::kernel::smt {
// The components of a value of a kernel: a Bool or a Word for each.
using Value = std::vector<Term>;
uint64_t largest(Element); // of the words that stand for it
// One component of an operation without effects on these components of its
// operands. Floating-point results are unknown, but equal operands give equal
// results.
Term applyOperation(Terms &, const Expression &, const Value &operands);
Value reinterpret(Terms &, Type from, Type to, const Value &);
// Values of the unknowns for which the index is the element, if it is a sum of
// their multiples, of which each exceeds all smaller ones together. This is a
// guess that needs a proof. Unknowns that do not matter take their own value or
// the lowest one.
std::map<Term, Term> invert(Terms &, Term index,
                            const std::vector<Term> &unknowns,
                            const std::vector<Term> &own, Term element,
                            bool lowest);
} // namespace sconeml::kernel::smt
#endif
