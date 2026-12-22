#include "akavion/protocol/run_v4_live.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>

#include "run_v4_live_json.h"
namespace akavion::protocol::run {
std::string_view label(Source value) noexcept {
  switch (value) {
    case Source::RuntimeObservation:
      return "runtime_observation";
    case Source::TestScaffold:
      return "test_scaffold";
  }
  return {};
}
std::string_view label(Validation value) noexcept {
  switch (value) {
    case Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome:
      return "cpu_tested_only_cuda_vllm_unvalidated_no_outcome";
  }
  return {};
}
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
namespace d = m2f1::detail;
std::string_view label(LiveSchemaV2 value) noexcept {
  switch (value) {
    case LiveSchemaV2::V2:
      return "akavion.live-prefix.v2";
  }
  return {};
}
std::string_view label(LiveScopeV2 value) noexcept {
  switch (value) {
    case LiveScopeV2::CandidateOnly:
      return "actual_generation_rewards_and_runtime_composed_hook_prefix_"
             "candidate_only";
  }
  return {};
}
std::string_view label(CoverageReason value) noexcept {
  switch (value) {
    case CoverageReason::FirstWindow:
      return "first_window";
    case CoverageReason::NoZeroRow:
      return "no_zero_row";
    case CoverageReason::NoMicrostepSaved:
      return "no_microstep_saved";
    case CoverageReason::NonfiniteAdvantage:
      return "nonfinite_advantage";
    case CoverageReason::NonfiniteZeroRowForward:
      return "nonfinite_zero_row_forward";
    case CoverageReason::ProbeFailed:
      return "probe_failed";
    case CoverageReason::AccumulationWindow:
      return "accumulation_window";
    case CoverageReason::InputsNotBuffered:
      return "inputs_not_buffered";
    case CoverageReason::UnexpectedBatchKeys:
      return "unexpected_batch_keys";
    case CoverageReason::RowShape:
      return "row_shape";
    case CoverageReason::UnrecognizedTrainerSource:
      return "unrecognized_trainer_source";
    case CoverageReason::Tools:
      return "tools";
    case CoverageReason::StochasticForward:
      return "stochastic_forward";
    case CoverageReason::NoEngineMismatchCorrection:
      return "no_engine_mismatch_correction";
    case CoverageReason::MisalignedGeneration:
      return "misaligned_generation";
    case CoverageReason::UnsupportedLossType:
      return "unsupported_loss_type";
    case CoverageReason::UnknownRatioMode:
      return "unknown_ratio_mode";
    case CoverageReason::MultiProcess:
      return "multi_process";
    case CoverageReason::Disabled:
      return "disabled";
  }
  return {};
}
namespace {
// Keep overflow refusal independent of the protocol's narrower count caps.
std::expected<std::uint64_t, Error> checked_sum(
    std::initializer_list<std::uint64_t> terms) {
  std::uint64_t sum{};
  for (const auto term : terms) {
    if (term > std::numeric_limits<std::uint64_t>::max() - sum)
      return d::invalid;
    sum += term;
  }
  return sum;
}
std::expected<std::uint64_t, Error> total(const ReasonCounts& counts) {
  if (!d::enums_valid(counts)) return d::invalid;
  std::uint64_t sum{};
  for (const auto& [reason, count] : counts.values) {
    (void)reason;
    if (count == 0 || count > 10000000) return d::invalid;
    const auto next = checked_sum({sum, count});
    if (!next) return d::invalid;
    sum = *next;
  }
  return sum;
}
bool hex(std::string_view text, std::size_t length) {
  return text.size() == length && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
std::uint64_t count(const ReasonCounts& counts, CoverageReason reason) {
  const auto i = counts.values.find(reason);
  return i == counts.values.end() ? 0 : i->second;
}
}  // namespace
std::expected<void, Error> ComposedCounters::validate() const {
  const auto& c = *this;
  const std::array scalar{c.rollout_batches, c.one_forward_batches,  c.windows,
                          c.packed_windows,  c.all_zero_windows,     c.rows,
                          c.gradient_rows,   c.witness_rows,         c.probes,
                          c.probe_failures,  c.late_rescoring_passes};
  if (!d::enums_valid(c) ||
      std::ranges::any_of(scalar, [](auto n) { return n > 1000000000; }))
    return d::invalid;
  const auto b = total(c.pinned_batches), u = total(c.unpacked_windows),
             p = total(c.pinned_windows);
  if (!b || !u || !p) return d::invalid;
  const auto batches = checked_sum({c.one_forward_batches, *b});
  const auto windows = checked_sum({c.packed_windows, *u, *p});
  const auto rows = checked_sum({c.gradient_rows, c.witness_rows});
  const auto probe_capacity = checked_sum({c.packed_windows, c.probe_failures});
  if (!batches || !windows || !rows || !probe_capacity) return d::invalid;
  if (*batches != c.rollout_batches || c.windows != c.one_forward_batches ||
      *windows != c.windows || c.all_zero_windows > c.packed_windows ||
      c.rows != *rows || c.late_rescoring_passes != *p ||
      c.probe_failures > c.probes || c.probes > *probe_capacity ||
      (c.probe_failures > 0 && !c.disabled) ||
      count(c.pinned_windows, CoverageReason::ProbeFailed) !=
          c.probe_failures ||
      (c.disabled && c.probe_failures == 0 &&
       !c.pinned_batches.values.contains(CoverageReason::Disabled)) ||
      (c.pinned_batches.values.contains(CoverageReason::ProbeFailed) &&
       (c.probe_failures == 0 || !c.disabled)))
    return d::invalid;
  for (const auto& [reason, n] : c.pinned_batches.values) {
    (void)n;
    if (reason == CoverageReason::FirstWindow ||
        reason == CoverageReason::NoZeroRow ||
        reason == CoverageReason::NoMicrostepSaved ||
        reason == CoverageReason::NonfiniteAdvantage ||
        reason == CoverageReason::NonfiniteZeroRowForward)
      return d::invalid;
  }
  for (const auto& [reason, n] : c.unpacked_windows.values) {
    (void)n;
    if (reason != CoverageReason::FirstWindow &&
        reason != CoverageReason::NoZeroRow &&
        reason != CoverageReason::NoMicrostepSaved)
      return d::invalid;
  }
  for (const auto& [reason, n] : c.pinned_windows.values) {
    (void)n;
    if (reason != CoverageReason::NonfiniteAdvantage &&
        reason != CoverageReason::NonfiniteZeroRowForward &&
        reason != CoverageReason::ProbeFailed)
      return d::invalid;
  }
  return {};
}
std::expected<void, Error> LiveV2::validate() const {
  // No profile/device admission is implied by this intrinsic validator.
  if (!d::enums_valid(*this) || !hex(trial_id, 32) ||
      !hex(profile_sha256, 64) || !hex(report_sha256, 64) || created_at == 0 ||
      created_at > 4102444800ULL || runtime != profile::Runtime::V080 ||
      stack.runtime != runtime || warmup_steps == 0 || warmup_steps > 16 ||
      window_steps == 0 || window_steps > 64 || horizon_steps > 10000000 ||
      all_in_host_wall_us == 0 || all_in_host_wall_us > 86400000000ULL)
    return d::invalid;
  const auto observed_steps = checked_sum({warmup_steps, window_steps});
  if (!observed_steps || *observed_steps >= horizon_steps ||
      (complete &&
       (!counters.complete || counters.rollout_batches != *observed_steps)))
    return d::invalid;
  return counters.validate();
}
std::expected<LiveV2, Error> LiveV2::parse(std::string_view bytes) {
  auto value = decode_value<LiveV2>(bytes);
  if (!value || !value->validate()) return d::invalid;
  return value;
}
std::expected<std::string, Error> LiveV2::to_bytes() const {
  if (!validate()) return d::invalid;
  auto value = serialize_value(*this);
  if (!value || value->size() >= max_live_bytes) return d::invalid;
  *value += '\n';
  return value;
}
template <LiveDto T>
std::expected<T, Error> decode_value(std::string_view bytes) {
  return d::decode<T>(bytes);
}
template <LiveScalar T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return d::decode<T>(bytes);
}
template <typename T>
  requires(LiveDto<T> || LiveScalar<T>)
std::expected<std::string, Error> serialize_value(const T& value) {
  return d::serialize(value);
}
#define AKAVION_LIVE_DTO(T)                                           \
  template std::expected<T, Error> decode_value<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(const T&);
AKAVION_LIVE_DTO(ReasonCounts)
AKAVION_LIVE_DTO(ComposedCounters)
AKAVION_LIVE_DTO(LiveV2)
#undef AKAVION_LIVE_DTO
#define AKAVION_LIVE_SCALAR(T)                                         \
  template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(const T&);
AKAVION_LIVE_SCALAR(LiveSchemaV2)
AKAVION_LIVE_SCALAR(LiveScopeV2)
AKAVION_LIVE_SCALAR(CoverageReason)
AKAVION_LIVE_SCALAR(run::Source)
AKAVION_LIVE_SCALAR(run::Validation)
#undef AKAVION_LIVE_SCALAR
}  // namespace akavion::protocol::run_v4
