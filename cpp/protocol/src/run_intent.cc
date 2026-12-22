#include "akavion/protocol/run_intent.h"

#include <algorithm>

#include "run_intent_json.h"
namespace akavion::protocol::run {
namespace d = m2h1::detail;
std::string_view label(ForecastMode value) noexcept {
  switch (value) {
    case ForecastMode::None:
      return "none";
    case ForecastMode::ConditionalEmpiricalLivePrefixAcknowledged:
      return "conditional_empirical_live_prefix_acknowledged";
  }
  return {};
}
std::string_view label(LiveSchema value) noexcept {
  switch (value) {
    case LiveSchema::V1:
      return "akavion.live-prefix.v1";
  }
  return {};
}
std::string_view label(LiveScope value) noexcept {
  switch (value) {
    case LiveScope::ActualGenerationRewardsAndRuntimeFusionHookPrefix:
      return "actual_generation_rewards_and_runtime_fusion_hook_prefix";
  }
  return {};
}
template <IntentDto T>
std::expected<T, Error> decode_value(std::string_view bytes) {
  return d::decode<T>(bytes, max_serde_helper_bytes);
}
template <IntentScalar T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_serde_helper_bytes);
}
template <IntentScalar T>
std::expected<T, Error> try_from(std::string_view text) {
  for (const auto candidate : d::enum_values<T>())
    if (text == label(candidate)) return candidate;
  return d::invalid;
}
template <typename T>
  requires(IntentDto<T> || IntentScalar<T>)
std::expected<std::string, Error> serialize_value(const T& value) {
  return d::serialize(value);
}
#define AKAVION_INTENT_DTO(T)                                         \
  template std::expected<T, Error> decode_value<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(const T&);
AKAVION_INTENT_DTO(Pair)
AKAVION_INTENT_DTO(Live)
AKAVION_INTENT_DTO(Intent)
#undef AKAVION_INTENT_DTO
#define AKAVION_INTENT_SCALAR(T)                                       \
  template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  template std::expected<T, Error> try_from<T>(std::string_view);      \
  template std::expected<std::string, Error> serialize_value<T>(const T&);
AKAVION_INTENT_SCALAR(ForecastMode)
AKAVION_INTENT_SCALAR(LiveSchema)
AKAVION_INTENT_SCALAR(LiveScope)
AKAVION_INTENT_SCALAR(Start)
AKAVION_INTENT_SCALAR(CostScope)
AKAVION_INTENT_SCALAR(Source)
AKAVION_INTENT_SCALAR(Validation)
#undef AKAVION_INTENT_SCALAR
namespace {
bool hex(std::string_view text, std::size_t size) {
  return text.size() == size && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool time(std::uint64_t value) { return value >= 1 && value <= 4102444800ULL; }
}  // namespace
std::expected<Live, Error> Live::parse(std::string_view bytes) {
  auto value = d::decode<Live>(bytes, max_live_bytes);
  if (!value || !value->validate()) return d::invalid;
  return value;
}
std::expected<void, Error> Live::validate() const {
  // R run.rs:196-234. Earlier small operand guards precede their sum.
  if (!hex(trial_id, 32) || !hex(profile_sha256, 64) ||
      !hex(report_sha256, 64) || !time(created_at) ||
      (runtime != profile::Runtime::V050 && runtime != profile::Runtime::V060 &&
       runtime != profile::Runtime::V070) ||
      warmup_steps < 1 || warmup_steps > 16 || window_steps < 1 ||
      window_steps > 64 || horizon_steps > 10000000 ||
      warmup_steps + window_steps >= horizon_steps ||
      all_in_host_wall_us > 86400000000ULL || pairs.size() < 3 ||
      pairs.size() > 8)
    return d::invalid;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    const auto& p = pairs[i];
    const auto expected = i % 2 == 0 ? qualification::PairOrder::BaselineFirst
                                     : qualification::PairOrder::CandidateFirst;
    if (p.order != expected || p.baseline_ns == 0 || p.candidate_ns == 0 ||
        p.baseline_ns > 86400000000000ULL ||
        p.candidate_ns > 86400000000000ULL ||
        p.baseline_observer_ns > p.baseline_ns ||
        p.candidate_observer_ns > p.candidate_ns || p.fused_batches > 1000000 ||
        p.fused_forwards > 1000000 || p.fallback_batches > 1000000)
      return d::invalid;
  }
  // Safe Rust cannot construct invalid enum discriminants or malformed String.
  // Native-only representation refusal, not another semantic/admission gate.
  if (!d::representable(*this)) return d::invalid;
  return {};
}
std::expected<std::string, Error> Live::to_bytes() const {
  if (!validate()) return d::invalid;
  auto out = d::serialize(*this);
  if (!out) return d::invalid;
  out->push_back('\n');
  return out;
}
std::expected<void, Error> Intent::validate() const {
  // R run.rs:248-267: optional Live first. No evidence relationship/forecast
  // acknowledgement/completeness/cost-sum rule belongs to this method.
  if (live && !live->validate()) return d::invalid;
  if (costs) {
    const auto& c = *costs;
    if (!hex(c.campaign_id, 32) || !hex(c.profile_sha256, 64) ||
        !hex(c.report_sha256, 64) || !hex(c.live_sha256, 64) ||
        !time(c.opened_at) || !time(c.closed_at) || c.closed_at < c.opened_at ||
        c.enclosing_wall_us > 2592000000000ULL ||
        c.additional_cost_upper_us > 2592000000000ULL ||
        c.activation_upper_us > 86400000000ULL)
      return d::invalid;
  }
  if (!d::representable(*this)) return d::invalid;
  return {};
}
std::expected<Intent, Error> Intent::parse(std::string_view bytes) {
  auto value = d::decode<Intent>(bytes, max_intent_bytes);
  if (!value || !value->validate()) return d::invalid;
  return value;
}
}  // namespace akavion::protocol::run
