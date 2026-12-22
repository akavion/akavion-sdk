#include "akavion/probe/sequence.h"

#include <limits>

namespace akavion::probe {
std::expected<std::uint64_t, SequenceError> NextSequence(
    const Envelope& envelope) noexcept {
  if (envelope.sequence() == std::numeric_limits<std::uint64_t>::max()) {
    return std::unexpected(SequenceError::kExhausted);
  }
  return envelope.sequence() + 1;
}
}  // namespace akavion::probe
