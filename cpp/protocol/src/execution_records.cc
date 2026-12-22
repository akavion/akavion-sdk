#include "akavion/protocol/execution_records.h"

#include <algorithm>
#include <array>
#include <span>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/qualification.h"
#include "execution_records_json.h"

namespace akavion::protocol::execution {
namespace d = detail;
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
constexpr auto mismatch = std::unexpected(Error::BindingMismatch);
std::expected<std::string, Error> digest(std::string_view bytes) {
  const auto result = crypto::sha256(std::span<const std::uint8_t>{
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  if (!result) return invalid;
  auto encoded = crypto::lower_hex(*result);
  if (!encoded) return invalid;
  return std::move(*encoded);
}
}  // namespace
std::string_view label(TrainingSchemaV3 value) noexcept {
  switch (value) {
    case TrainingSchemaV3::V3:
      return "akavion.training-local.v3";
  }
  return {};
}
std::string_view label(LiveArmSchemaV2 value) noexcept {
  switch (value) {
    case LiveArmSchemaV2::V2:
      return "akavion.live-arm-local.v2";
  }
  return {};
}
std::string_view label(TrainingStatusV3 value) noexcept {
  switch (value) {
    case TrainingStatusV3::Complete:
      return "complete";
    case TrainingStatusV3::StaticComposedRefused:
      return "static_composed_refused";
    case TrainingStatusV3::RefusedBeforeUpdate:
      return "refused_before_update";
    case TrainingStatusV3::FailedPartial:
      return "failed_partial";
  }
  return {};
}
std::string_view label(TrainingReasonV3 value) noexcept {
  switch (value) {
    case TrainingReasonV3::StaticComposedRefused:
      return "static_composed_refused";
    case TrainingReasonV3::ComposedExactGuardFailed:
      return "composed_exact_guard_failed";
    case TrainingReasonV3::RuntimeGuardDrift:
      return "runtime_guard_drift";
    case TrainingReasonV3::PartialStop:
      return "partial_stop";
    case TrainingReasonV3::BackendException:
      return "backend_exception";
  }
  return {};
}
std::string_view label(TransitiveImports value) noexcept {
  switch (value) {
    case TransitiveImports::Unbound:
      return "unbound";
  }
  return {};
}
std::expected<TrainingRecordV3, Error> TrainingRecordV3::parse(
    std::string_view bytes) {
  auto value = d::decode<TrainingRecordV3>(bytes, 8192, true);
  if (!value) return invalid;
  if (auto checked = value->validate(); !checked)
    return std::unexpected(checked.error());
  return value;
}
std::expected<void, Error> TrainingRecordV3::validate() const {
  const auto& r = *this;
  // Rust cannot construct invalid enum discriminants. Fail closed for C++
  // casts.
  if (label(r.schema).empty() || label(r.status).empty() ||
      (r.reason && label(*r.reason).empty()) ||
      strategy::label(r.composition).empty() || run::label(r.source).empty() ||
      label(r.transitive_imports).empty() ||
      r.runtime_version != profile::Runtime::V080 ||
      !d::valid_native_binding_v080(r.native) || r.resumable ||
      r.last_completed_optimizer_step > 10000000 ||
      r.native_event_count != r.last_completed_optimizer_step)
    return invalid;
  // The step bound above precedes addition; both terms now provably fit u64.
  const auto fallback_limit = r.last_completed_optimizer_step +
                              static_cast<std::uint64_t>(r.partial_state);
  if (r.fallback_batches > fallback_limit) return invalid;
  const std::array costs{r.monitor_overhead_ns, r.startup_us,
                         r.event_log_dropped_events, r.event_log_dropped_bytes,
                         r.all_in_host_wall_us};
  if (std::ranges::any_of(costs,
                          [](auto n) { return n > 1000000000000000ULL; }) ||
      (r.composition == strategy::Composition::Baseline &&
       r.composed_counters_complete))
    return invalid;
  switch (r.status) {
    case TrainingStatusV3::Complete:
      if (r.reason || r.partial_state) return invalid;
      break;
    case TrainingStatusV3::StaticComposedRefused:
      if (r.composition != strategy::Composition::ComposedExact ||
          r.last_completed_optimizer_step != 0 || r.partial_state ||
          (r.reason != TrainingReasonV3::StaticComposedRefused &&
           r.reason != TrainingReasonV3::ComposedExactGuardFailed))
        return invalid;
      break;
    case TrainingStatusV3::RefusedBeforeUpdate:
      if (r.last_completed_optimizer_step != 0 || r.partial_state || !r.reason)
        return invalid;
      break;
    case TrainingStatusV3::FailedPartial:
      if (!r.partial_state || !r.reason) return invalid;
      break;
  }
  return {};
}
std::expected<LiveArmLocalV2, Error> LiveArmLocalV2::parse(
    std::string_view bytes) {
  auto value = d::decode<LiveArmLocalV2>(bytes, 16384, true);
  if (!value) return invalid;
  const auto& r = *value;
  if (r.runtime_version != profile::Runtime::V080 ||
      r.runtime_version != r.evidence.runtime || !d::hex(r.worker_id, 32) ||
      !d::valid_native_binding_v080(r.native))
    return invalid;
  if (auto checked = r.evidence.validate(); !checked)
    return std::unexpected(checked.error());
  return value;
}
std::expected<void, Error> LiveArmLocalV2::check(LiveArmBindings input) const {
  // Rust serializes self then parses it: encoded outer cap precedes held
  // inputs.
  const auto bytes = serialize_value(*this);
  if (!bytes) return invalid;
  const auto own = parse(*bytes);
  if (!own) return std::unexpected(own.error());
  const auto p = profile::ProfileSummaryV2::parse(input.profile);
  if (!p) return std::unexpected(p.error());
  const auto report = qualification::Summary::parse(input.report);
  if (!report) return std::unexpected(report.error());
  const auto& l = evidence;
  if (worker_id != input.worker_id || l.trial_id != input.trial_id ||
      native != input.native)
    return mismatch;
  // Preserve short circuit ordering and map native crypto failure to the native
  // failure label, never a fake hash or a false domain binding refusal.
  const auto profile_hash = digest(input.profile);
  if (!profile_hash) return invalid;
  if (l.profile_sha256 != *profile_hash) return mismatch;
  const auto report_hash = digest(input.report);
  if (!report_hash) return invalid;
  if (l.report_sha256 != *report_hash ||
      p->stack.runtime != profile::Runtime::V080 || l.stack != p->stack ||
      l.device != p->device ||
      l.gradient_checkpointing != p->method.gradient_checkpointing ||
      l.horizon_steps != p->lifecycle.horizon_steps ||
      report->profile_id != p->profile_id || report->stack != p->stack ||
      report->device != p->device ||
      report->contract.bundle != qualification::Bundle::Composed)
    return mismatch;
  return {};
}
std::expected<TrainingRecordV3, Error> decode_training_record(
    std::string_view bytes) {
  return d::decode<TrainingRecordV3>(bytes, max_dto_bytes, false);
}
std::expected<LiveArmLocalV2, Error> decode_live_arm(std::string_view bytes) {
  return d::decode<LiveArmLocalV2>(bytes, max_dto_bytes, false);
}
#define AKAVION_LOCAL_WRITE(T)                                        \
  std::expected<std::string, Error> serialize_value(const T& value) { \
    return d::serialize(value);                                       \
  }
AKAVION_LOCAL_WRITE(TrainingRecordV3)
AKAVION_LOCAL_WRITE(LiveArmLocalV2)
AKAVION_LOCAL_WRITE(TrainingSchemaV3)
AKAVION_LOCAL_WRITE(LiveArmSchemaV2)
AKAVION_LOCAL_WRITE(TrainingStatusV3)
AKAVION_LOCAL_WRITE(TrainingReasonV3)
AKAVION_LOCAL_WRITE(TransitiveImports)
#undef AKAVION_LOCAL_WRITE

template <ExecutionRecordScalar T>
std::expected<T, Error> try_from(std::string_view token) {
  for (const auto candidate : d::Enum<T>::values)
    if (token == label(candidate)) return candidate;
  return invalid;
}
template <ExecutionRecordScalar T>
std::expected<T, Error> decode_execution_record_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_dto_bytes, false);
}
#define AKAVION_LOCAL_INSTANTIATE(T)                                  \
  template std::expected<T, Error> try_from<T>(std::string_view);     \
  template std::expected<T, Error> decode_execution_record_scalar<T>( \
      std::string_view);
AKAVION_LOCAL_INSTANTIATE(TrainingSchemaV3)
AKAVION_LOCAL_INSTANTIATE(LiveArmSchemaV2)
AKAVION_LOCAL_INSTANTIATE(TrainingStatusV3)
AKAVION_LOCAL_INSTANTIATE(TrainingReasonV3)
AKAVION_LOCAL_INSTANTIATE(TransitiveImports)
#undef AKAVION_LOCAL_INSTANTIATE
}  // namespace akavion::protocol::execution
