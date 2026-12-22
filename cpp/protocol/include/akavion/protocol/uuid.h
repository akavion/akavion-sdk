#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <expected>
#include <string_view>

namespace akavion::protocol {

enum class Error : std::uint8_t {
  InvalidArtifact,
  StaleArtifact,
  BindingMismatch,
  UnpermittedAdvice
};
[[nodiscard]] constexpr std::string_view error_label(Error value) noexcept {
  switch (value) {
    case Error::InvalidArtifact:
      return "invalid_artifact";
    case Error::StaleArtifact:
      return "stale_artifact";
    case Error::BindingMismatch:
      return "binding_mismatch";
    case Error::UnpermittedAdvice:
      return "unpermitted_advice";
  }
  return "invalid_artifact";
}

// Canonical lowercase RFC-variant UUIDv4. Validation only; no ID generation.
class UuidV4 {
 public:
  [[nodiscard]] static std::expected<UuidV4, Error> parse(
      std::string_view value);

  // Borrows this value's fixed storage; invalidated when the object is
  // destroyed.
  [[nodiscard]] std::string_view as_str() const noexcept {
    return {value_.data(), value_.size()};
  }
  auto operator<=>(const UuidV4&) const = default;

 private:
  explicit UuidV4(std::array<char, 36> value) : value_(value) {}
  std::array<char, 36> value_;
};

}  // namespace akavion::protocol
