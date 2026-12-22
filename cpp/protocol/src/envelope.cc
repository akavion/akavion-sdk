#include "akavion/probe/envelope.h"

#include <glaze/glaze.hpp>
#include <utility>

namespace akavion::probe::detail {
struct WireEnvelope {
  std::uint32_t schema{};
  std::uint64_t sequence{};
  bool schema_seen{};
  bool sequence_seen{};
};

struct ReadOptions : glz::opts {
  bool validate_trailing_whitespace = true;
};
}  // namespace akavion::probe::detail

// Reject repeated literal field names. This pinned Glaze typed-object reader
// rejects escaped key spellings, including aliases, before these handlers.
// That stricter probe behavior is a known gap versus the Rust wire reference.
template <>
struct glz::meta<akavion::probe::detail::WireEnvelope> {
  using T = akavion::probe::detail::WireEnvelope;
  static constexpr auto value = glz::object(
      "schema",
      glz::custom<[](T& target, std::uint32_t value, glz::context& context) {
        if (std::exchange(target.schema_seen, true)) {
          context.error = glz::error_code::syntax_error;
        }
        target.schema = value;
      },
                  &T::schema>,
      "sequence",
      glz::custom<[](T& target, std::uint64_t value, glz::context& context) {
        if (std::exchange(target.sequence_seen, true)) {
          context.error = glz::error_code::syntax_error;
        }
        target.sequence = value;
      },
                  &T::sequence>);
};

namespace akavion::probe {
Envelope::Envelope(std::uint64_t sequence, std::string bytes)
    : sequence_(sequence), bytes_(std::move(bytes)) {}

std::expected<Envelope, DecodeError> Envelope::Decode(std::string_view input) {
  if (input.empty() || input.size() > kMaxEnvelopeBytes) {
    return std::unexpected(DecodeError::kInvalidEnvelope);
  }
  detail::WireEnvelope wire{};
  constexpr auto options = [] {
    detail::ReadOptions result{};
    result.null_terminated = false;
    result.error_on_missing_keys = true;
    return result;
  }();
  if (glz::read<options>(wire, input) || !wire.schema_seen ||
      !wire.sequence_seen || wire.schema != 1) {
    return std::unexpected(DecodeError::kInvalidEnvelope);
  }
  return Envelope(wire.sequence, std::string(input));
}
}  // namespace akavion::probe
