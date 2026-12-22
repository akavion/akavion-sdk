#include "akavion/protocol/execution.h"

#include <utility>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/crypto.h"
#include "execution_json.h"

namespace akavion::protocol::execution {
namespace d = detail;
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
std::expected<std::string, Error> hash(std::string_view bytes) {
  const auto digest = crypto::sha256(
      {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  if (!digest) return invalid;
  auto text = crypto::lower_hex(*digest);
  if (!text) return invalid;
  return std::move(*text);
}
}  // namespace
std::string_view label(Launch value) noexcept {
  switch (value) {
    case Launch::InProcess:
      return "in_process";
  }
  return {};
}
std::string_view label(LocalProfileStatus value) noexcept {
  switch (value) {
    case LocalProfileStatus::Complete:
      return "COMPLETE";
  }
  return {};
}
std::string_view label(ManifestV4Schema value) noexcept {
  switch (value) {
    case ManifestV4Schema::V4:
      return "akavion.local-training-manifest.v4";
  }
  return {};
}
std::string_view label(LocalProfileSchemaV3 value) noexcept {
  switch (value) {
    case LocalProfileSchemaV3::V3:
      return "akavion.profile-local.v3";
  }
  return {};
}
template <ScalarEnum T>
std::expected<T, Error> scalar_from_label(std::string_view text) {
  for (const auto value : d::Enum<T>::values)
    if (text == label(value)) return value;
  return invalid;
}
template <ScalarEnum T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_dto_bytes, false);
}
template <ScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_EXECUTION_SCALAR(T)                                        \
  template std::expected<T, Error> scalar_from_label<T>(std::string_view); \
  template std::expected<T, Error> decode_scalar<T>(std::string_view);     \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_EXECUTION_SCALAR(Launch)
AKAVION_EXECUTION_SCALAR(LocalProfileStatus)
AKAVION_EXECUTION_SCALAR(ManifestV4Schema)
AKAVION_EXECUTION_SCALAR(LocalProfileSchemaV3)
#undef AKAVION_EXECUTION_SCALAR
std::expected<NativeBinding, Error> decode_native_binding(
    std::string_view bytes) {
  return d::decode<NativeBinding>(bytes, max_dto_bytes, false);
}
std::expected<ProductiveProfileBindingV3, Error> decode_profile_local_v3(
    std::string_view bytes) {
  return d::decode<ProductiveProfileBindingV3>(bytes, max_dto_bytes, false);
}
std::expected<ExecutionManifestV4, Error> decode_manifest_v4(
    std::string_view bytes) {
  return d::decode<ExecutionManifestV4>(bytes, max_dto_bytes, false);
}
std::expected<std::string, Error> serialize_value(const NativeBinding& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ProductiveProfileBindingV3& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ExecutionManifestV4& value) {
  return d::serialize(value);
}
std::expected<ProductiveProfileBindingV3, Error>
ProductiveProfileBindingV3::parse(std::string_view bytes) {
  auto binding =
      d::decode<ProductiveProfileBindingV3>(bytes, max_manifest_bytes, true);
  if (!binding || binding->runtime_version != profile::Runtime::V080 ||
      !d::hex(binding->profile_id, 32) ||
      !d::hex(binding->candidate_sha256, 64) ||
      !d::hex(binding->entrypoint_sha256, 64) ||
      !d::valid_native_binding_v080(binding->native) ||
      (binding->rng_snapshot_sha256 &&
       !d::hex(*binding->rng_snapshot_sha256, 64)))
    return invalid;
  return binding;
}
std::expected<ExecutionManifestV4, Error> ExecutionManifestV4::parse(
    std::string_view bytes) {
  auto manifest =
      d::decode<ExecutionManifestV4>(bytes, max_manifest_bytes, true);
  if (!manifest || !manifest->validate()) return invalid;
  return manifest;
}
std::expected<void, Error> ExecutionManifestV4::validate() const {
  // Rust fields cannot contain invalid enum bits or UTF-8; reject those native
  // values too, including fields that semantic checks do not otherwise use.
  if (!d::serialize(*this) || !d::hex(config_sha256, 64) ||
      !d::hex(profile_sha256, 64) || !d::hex(entrypoint_sha256, 64) ||
      !d::hex(request_sha256, 64) || !d::hex(response_sha256, 64) ||
      !d::valid_native_binding_v080(native) || horizon_steps == 0 ||
      horizon_steps > 10000000 ||
      activation_upper_us != run_v4::activation_upper_us ||
      activation_start_uptime_us == 0 || admitted_at == 0 ||
      admitted_at > 4102444800ULL)
    return invalid;
  return {};
}
std::expected<run_v4::CheckedRunPlanV4, Error> ExecutionManifestV4::check(
    InProcessBindings input) const {
  if (!validate()) return invalid;
  // Preserve short-circuit comparison order. A native hash failure refuses;
  // no fabricated digest can accidentally pass a binding comparison.
  const auto request_hash = hash(input.request);
  if (!request_hash) return invalid;
  if (request_sha256 != *request_hash)
    return std::unexpected(Error::BindingMismatch);
  const auto response_hash = hash(input.response);
  if (!response_hash) return invalid;
  if (response_sha256 != *response_hash)
    return std::unexpected(Error::BindingMismatch);
  const auto local_hash = hash(input.local_profile);
  if (!local_hash) return invalid;
  if (profile_sha256 != *local_hash ||
      entrypoint_sha256 != input.entrypoint_sha256 || native != input.native)
    return std::unexpected(Error::BindingMismatch);
  auto plan =
      run_v4::check_admitted_v4(input.request, input.response, admitted_at);
  if (!plan) return std::unexpected(plan.error());
  const auto local = ProductiveProfileBindingV3::parse(input.local_profile);
  if (!local) return std::unexpected(local.error());
  const auto profile = run_v4::configuration(input.candidate);
  if (!profile) return std::unexpected(profile.error());
  if (profile->stack.runtime != profile::Runtime::V080 ||
      local->profile_id != profile->profile_id)
    return std::unexpected(Error::BindingMismatch);
  const auto candidate_hash = hash(input.candidate);
  if (!candidate_hash) return invalid;
  if (local->candidate_sha256 != *candidate_hash)
    return std::unexpected(Error::BindingMismatch);
  const auto plan_profile_hash = plan->profile_sha256();
  if (!plan_profile_hash) return invalid;
  if (local->candidate_sha256 != *plan_profile_hash ||
      local->entrypoint_sha256 != entrypoint_sha256 ||
      local->native != native ||
      config_sha256 != plan->request().config_sha256() ||
      horizon_steps != profile->lifecycle.horizon_steps ||
      activation_upper_us != plan->response().activation_upper_us)
    return std::unexpected(Error::BindingMismatch);
  if (composition != plan->response().composition)
    return std::unexpected(Error::UnpermittedAdvice);
  return plan;
}
std::expected<run_v4::CheckedRunPlanV4, Error> ExecutionManifestV4::check_fresh(
    InProcessBindings input, std::uint64_t now) const {
  if (now < admitted_at || now > 4102444800ULL)
    return std::unexpected(Error::StaleArtifact);
  auto plan = check(input);
  if (!plan) return std::unexpected(plan.error());
  if (now >= plan->response().expires_at)
    return std::unexpected(Error::StaleArtifact);
  return plan;
}
std::expected<void, Error> ExecutionManifestV4::check_activation(
    std::uint64_t uptime_us) const {
  if (!validate()) return invalid;
  if (uptime_us < activation_start_uptime_us ||
      uptime_us - activation_start_uptime_us >= activation_upper_us)
    return std::unexpected(Error::StaleArtifact);
  return {};
}
}  // namespace akavion::protocol::execution
