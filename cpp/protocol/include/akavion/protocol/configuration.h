#pragma once
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

#include "akavion/protocol/profile.h"
namespace akavion::protocol::run_v4 {
enum class ConfigurationSchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(ConfigurationSchema value) noexcept;
struct ConfigurationLifecycle {
  std::uint64_t horizon_steps{};
  std::uint64_t cycle_steps{};
  bool operator==(const ConfigurationLifecycle&) const = default;
};
// Owned mutable facts; construction and writing do not validate or authorize.
struct ConfigurationV1 {
  ConfigurationSchema schema{ConfigurationSchema::V1};
  std::string profile_id{};
  std::uint64_t created_at{};
  profile::Framework framework{profile::Framework::TrlGrpo};
  profile::Stack stack{};
  profile::Device device{};
  ConfigurationLifecycle lifecycle{};
  profile::Geometry geometry{};
  profile::Method method{};
  profile::Model model{};
  profile::Observed observed{};
  bool operator==(const ConfigurationV1&) const = default;
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// Direct configuration is parsed and validated. Historical profile v2 is
// validated as a profile and projected WITHOUT configuration validation.
[[nodiscard]] std::expected<ConfigurationV1, Error> configuration(
    std::string_view bytes);
// Bounded (8192 byte), object-form derived DTO subset. No semantic validation.
// Required nullable lora_rank_log2 stays required; weight_sync may be
// omitted/null.
[[nodiscard]] std::expected<ConfigurationV1, Error> decode_value(
    std::string_view bytes);
// Compact declared-field-order serde-equivalent value writer. Refuses invalid
// UTF-8 strings and forged enums, without semantic validation, newline,
// canonicalization/hash API, or an 8192-byte output cap.
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ConfigurationV1& value);
}  // namespace akavion::protocol::run_v4
