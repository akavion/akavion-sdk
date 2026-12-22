#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/run_v4_admission.h"

namespace akavion::protocol::execution {
inline constexpr std::size_t max_manifest_bytes = 8192;
// Development DTO decode domain, not a protocol cap. Writers have no byte cap.
inline constexpr std::size_t max_dto_bytes = 65537;
struct NativeBinding {
  std::string artifact_sha256;
  std::string build_identity;
  std::string abi;
  bool operator==(const NativeBinding&) const = default;
};
enum class Launch : std::uint8_t { InProcess };
enum class LocalProfileStatus : std::uint8_t { Complete };
enum class ManifestV4Schema : std::uint8_t { V4 };
enum class LocalProfileSchemaV3 : std::uint8_t { V3 };
[[nodiscard]] std::string_view label(Launch value) noexcept;
[[nodiscard]] std::string_view label(LocalProfileStatus value) noexcept;
[[nodiscard]] std::string_view label(ManifestV4Schema value) noexcept;
[[nodiscard]] std::string_view label(LocalProfileSchemaV3 value) noexcept;
template <typename T>
concept ScalarEnum =
    std::same_as<T, Launch> || std::same_as<T, LocalProfileStatus> ||
    std::same_as<T, ManifestV4Schema> || std::same_as<T, LocalProfileSchemaV3>;
// TryFrom<String>-equivalent label conversion, separate from JSON decoding.
template <ScalarEnum T>
[[nodiscard]] std::expected<T, Error> scalar_from_label(std::string_view text);
template <ScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view bytes);
template <ScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);

// Mutable untrusted DTOs. Construction/serialization confers no admission.
struct ProductiveProfileBindingV3 {
  LocalProfileSchemaV3 schema{LocalProfileSchemaV3::V3};
  LocalProfileStatus status{LocalProfileStatus::Complete};
  profile::Runtime runtime_version{profile::Runtime::V080};
  std::string profile_id;
  std::string candidate_sha256;
  std::string entrypoint_sha256;
  NativeBinding native;
  std::optional<std::string> rng_snapshot_sha256;
  bool operator==(const ProductiveProfileBindingV3&) const = default;
  [[nodiscard]] static std::expected<ProductiveProfileBindingV3, Error> parse(
      std::string_view bytes);
};
// All views/references borrow caller storage for this call only. Do not mutate
// it concurrently. Returned checked plans own their data and retain no views.
struct InProcessBindings {
  std::string_view request;
  std::string_view response;
  std::string_view local_profile;
  std::string_view candidate;
  std::string_view entrypoint_sha256;
  const NativeBinding& native;
};
struct ExecutionManifestV4 {
  ManifestV4Schema schema{ManifestV4Schema::V4};
  Launch launch{Launch::InProcess};
  strategy::Composition composition{strategy::Composition::Baseline};
  std::string config_sha256;
  std::string profile_sha256;
  std::string entrypoint_sha256;
  std::uint64_t activation_upper_us{};
  std::uint64_t activation_start_uptime_us{};
  std::uint64_t horizon_steps{};
  std::uint64_t admitted_at{};
  std::string request_sha256;
  std::string response_sha256;
  NativeBinding native;
  bool operator==(const ExecutionManifestV4&) const = default;
  [[nodiscard]] static std::expected<ExecutionManifestV4, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<run_v4::CheckedRunPlanV4, Error> check(
      InProcessBindings input) const;
  [[nodiscard]] std::expected<run_v4::CheckedRunPlanV4, Error> check_fresh(
      InProcessBindings input, std::uint64_t now) const;
  [[nodiscard]] std::expected<void, Error> check_activation(
      std::uint64_t uptime_us) const;

 private:
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// Bounded object-form derived-serde subset: strict syntax, decoded-key
// duplicate rejection, no semantic validation. Raw RNG null/omission both
// become None. Named parse additionally enforces value equivalence (RNG null is
// invalid).
[[nodiscard]] std::expected<NativeBinding, Error> decode_native_binding(
    std::string_view bytes);
[[nodiscard]] std::expected<ProductiveProfileBindingV3, Error>
decode_profile_local_v3(std::string_view bytes);
[[nodiscard]] std::expected<ExecutionManifestV4, Error> decode_manifest_v4(
    std::string_view bytes);
// Compact declaration-order serde bytes, no LF, semantic validation or cap.
// Forged enums and invalid UTF-8 (unrepresentable in Rust) refuse.
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const NativeBinding& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ProductiveProfileBindingV3& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ExecutionManifestV4& value);
}  // namespace akavion::protocol::execution
