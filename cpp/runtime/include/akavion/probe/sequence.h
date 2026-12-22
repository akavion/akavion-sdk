#ifndef AKAVION_PROBE_SEQUENCE_H_
#define AKAVION_PROBE_SEQUENCE_H_

#include <cstdint>
#include <expected>

#include "akavion/probe/envelope.h"

namespace akavion::probe {
enum class SequenceError : std::uint8_t { kExhausted };
// Development utility, not a productive/live runtime state machine.
[[nodiscard]] std::expected<std::uint64_t, SequenceError> NextSequence(
    const Envelope& envelope) noexcept;
}  // namespace akavion::probe
#endif  // AKAVION_PROBE_SEQUENCE_H_
