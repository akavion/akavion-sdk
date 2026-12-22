#include "akavion/probe/sequence.h"

#include <iostream>

int main() try {
  const auto zero =
      akavion::probe::Envelope::Decode(R"({"schema":1,"sequence":0})");
  const auto last = akavion::probe::Envelope::Decode(
      R"({"schema":1,"sequence":18446744073709551615})");
  if (!zero || !last) {
    std::cerr << "runtime test fixtures refused\n";
    return 1;
  }
  const auto next = akavion::probe::NextSequence(*zero);
  const auto exhausted = akavion::probe::NextSequence(*last);
  if (!next || *next != 1 || exhausted ||
      exhausted.error() != akavion::probe::SequenceError::kExhausted) {
    std::cerr << "sequence progression or overflow refusal differs\n";
    return 1;
  }
  return 0;
} catch (...) {
  return 1;
}
