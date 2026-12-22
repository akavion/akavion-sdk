#pragma once
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace akavion::runtime {
// Nonallocating diagnostics, mapped to PyValueError by pilot APIs, optional
// reason strings by Session APIs. Infrastructure exceptions are not refusals.
struct Failure {
  std::string_view code;
  bool operator==(const Failure&) const = default;
};
template <class T>
using Result = std::expected<T, Failure>;
inline std::unexpected<Failure> fail(std::string_view code) {
  return std::unexpected(Failure{code});
}
inline constexpr std::string_view native_runtime_version = "0.8.0";
// Host-supplied source identity and wall clock. A supplied runtime version
// must match the compiled reference version; it cannot relabel records.
struct HostIdentity {
  std::string build_identity;
  std::string runtime_version{"0.8.0"};
};
struct HostClock {
  std::optional<std::uint64_t> unix_seconds;
};
}  // namespace akavion::runtime
