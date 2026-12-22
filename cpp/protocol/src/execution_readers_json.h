// Private sibling metadata. Does not edit or widen the shared codec/0.8 policy.
#pragma once
#include "akavion/protocol/execution_readers.h"
#include "execution_json.h"
namespace akavion::protocol::execution::detail {
template <>
struct Record<HistoricalManifestV1> {
  using T = HistoricalManifestV1;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"strategy", &T::strategy},
      Field{"profile_sha256", &T::profile_sha256},
      Field{"factory_sha256", &T::factory_sha256},
      Field{"activation_upper_us", &T::activation_upper_us},
      Field{"activation_start_uptime_us", &T::activation_start_uptime_us},
      Field{"horizon_steps", &T::horizon_steps}};
};
template <>
struct Record<ExecutionManifest> {
  using T = ExecutionManifest;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"strategy", &T::strategy},
      Field{"profile_sha256", &T::profile_sha256},
      Field{"factory_sha256", &T::factory_sha256},
      Field{"activation_upper_us", &T::activation_upper_us},
      Field{"activation_start_uptime_us", &T::activation_start_uptime_us},
      Field{"horizon_steps", &T::horizon_steps},
      Field{"admitted_at", &T::admitted_at},
      Field{"request_sha256", &T::request_sha256},
      Field{"response_sha256", &T::response_sha256},
      Field{"attempt", &T::attempt},
      Field{"fallback", &T::fallback},
      Field{"native", &T::native}};
};
template <>
struct Record<ProductiveProfileBinding> {
  using T = ProductiveProfileBinding;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"status", &T::status},
                 Field{"runtime_version", &T::runtime_version},
                 Field{"profile_id", &T::profile_id},
                 Field{"candidate_sha256", &T::candidate_sha256},
                 Field{"entrypoint_sha256", &T::entrypoint_sha256},
                 Field{"native", &T::native}};
};
template <>
struct Record<ExecutionManifestV3> {
  using T = ExecutionManifestV3;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"launch", &T::launch},
      Field{"strategy", &T::strategy},
      Field{"profile_sha256", &T::profile_sha256},
      Field{"entrypoint_sha256", &T::entrypoint_sha256},
      Field{"activation_upper_us", &T::activation_upper_us},
      Field{"activation_start_uptime_us", &T::activation_start_uptime_us},
      Field{"horizon_steps", &T::horizon_steps},
      Field{"admitted_at", &T::admitted_at},
      Field{"request_sha256", &T::request_sha256},
      Field{"response_sha256", &T::response_sha256},
      Field{"native", &T::native}};
};
template <>
struct Enum<Fallback> {
  static constexpr std::array values{Fallback::None,
                                     Fallback::AcknowledgedStaticRefusal};
};
template <>
struct Enum<ManifestV1Schema> {
  static constexpr std::array values{ManifestV1Schema::V1};
};
template <>
struct Enum<ManifestV3Schema> {
  static constexpr std::array values{ManifestV3Schema::V3};
};
template <>
struct Enum<LocalProfileSchema> {
  static constexpr std::array values{LocalProfileSchema::V2};
};
// Reuse metadata already defined by M2e2, with the same existing public enum.
template <>
struct Enum<assessment::run::Strategy>
    : m2e2::detail::Enum<assessment::run::Strategy> {};
inline bool valid_native_binding_v070(const NativeBinding& binding) {
  constexpr std::string_view prefix = "akavion-native-0.7.0:";
  constexpr std::string_view separator = ":abi3-py311:";
  std::string_view identity = binding.build_identity;
  if (!identity.starts_with(prefix)) return false;
  identity.remove_prefix(prefix.size());
  const auto split =
      identity.find(separator);  // Rust split_once: first separator.
  if (split == std::string_view::npos) return false;
  const auto target = identity.substr(0, split);
  const auto digest = identity.substr(split + separator.size());
  return hex(binding.artifact_sha256, 64) && !target.empty() &&
         target.size() <= 64 &&
         std::ranges::all_of(target,
                             [](unsigned char c) {
                               return (c >= 'a' && c <= 'z') ||
                                      (c >= 'A' && c <= 'Z') ||
                                      (c >= '0' && c <= '9') || c == '_' ||
                                      c == '.' || c == '-';
                             }) &&
         hex(digest, 64) && binding.abi == "abi3-py311";
  // Digest suffix is deliberately not compared with artifact_sha256.
}
}  // namespace akavion::protocol::execution::detail
