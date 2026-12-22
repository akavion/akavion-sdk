#ifndef AKAVION_PROBE_ENVELOPE_H_
#define AKAVION_PROBE_ENVELOPE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace akavion::probe {

// Synthetic development schema. Not an existing Akavion wire/artifact version.
inline constexpr std::size_t kMaxEnvelopeBytes = 8192;
enum class DecodeError : std::uint8_t { kInvalidEnvelope };

class Envelope {
 public:
  // Owns original bytes. No reserialization, digest, authentication or
  // admission.
  [[nodiscard]] static std::expected<Envelope, DecodeError> Decode(
      std::string_view input);
  [[nodiscard]] std::uint64_t sequence() const noexcept { return sequence_; }
  // Borrow lasts until this Envelope is modified, moved from, or destroyed.
  [[nodiscard]] std::string_view original_bytes() const noexcept {
    return bytes_;
  }

 private:
  Envelope(std::uint64_t sequence, std::string bytes);
  std::uint64_t sequence_{};
  std::string bytes_;
};

}  // namespace akavion::probe
#endif  // AKAVION_PROBE_ENVELOPE_H_
