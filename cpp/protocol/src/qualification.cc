#include "akavion/protocol/qualification.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <limits>
#include <type_traits>

#include "akavion/protocol/crypto.h"
#include "qualification_json.h"
namespace akavion::protocol::qualification {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
struct StrictOptions : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
constexpr auto strict = [] {
  StrictOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.minified = false;
  options.partial_read = false;
  options.internal = 0;
  return options;
}();
struct WriteOptions : glz::opts {
  bool escape_control_characters = true;
};
constexpr WriteOptions write_options{};
std::string_view trim(std::string_view bytes) {
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  return bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
}
template <typename T>
struct Optional : std::false_type {};
template <typename T>
struct Optional<std::optional<T>> : std::true_type {};
template <typename T>
concept Record = requires { detail::Record<T>::fields; };
// Each call owns at most its declared record's fields (max 27). The bounded
// Glaze container stays local: 9.1.0 cannot move its nontrivial pair elements.
// Nested raw_json strings own storage; no map overwrites duplicate keys, and
// keys are decoded before occurrence checks, including escaped aliases.
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = trim(bytes);
  if constexpr (Record<T>) {
    constexpr auto metadata = detail::Record<T>::fields;
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false;
      bool valid = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... field) {
            (
                [&] {
                  if (key == field.key) {
                    found = true;
                    if (seen[index])
                      valid = false;
                    else {
                      seen[index] = true;
                      valid = read_value(value.*(field.member), raw.str);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !valid) return false;
    }
    return std::ranges::all_of(seen, [](bool present) { return present; });
  } else if constexpr (Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes)) return false;
    value = inner;
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<strict>(text, bytes)) return false;
    for (auto candidate : detail::Enum<T>::values) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    // serde_json rejects integer exponent/fraction forms and negative zero.
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    if (bytes.empty() || bytes == "-0") return false;
    auto digits = bytes.front() == '-' ? bytes.substr(1) : bytes;
    if (digits.empty() || !std::ranges::all_of(digits, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else {
    return !glz::read<strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes,
                               std::size_t limit = 8192) {
  if (bytes.empty() || bytes.size() > limit) return invalid;
  // Mandatory whole-document syntax/UTF-8 validation before pair extraction:
  // Glaze's pair reader alone accepts missing and trailing commas. This pass
  // has Glaze's fixed nesting limit; typed extraction follows a fixed tree.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  T value;
  if (!read_value(value, bytes)) return invalid;
  return value;
}

bool write_string(std::string& out, std::string_view text) {
  std::string encoded;
  if (glz::write<write_options>(text, encoded)) return false;
  // serde_json uses lowercase hex for control escapes, Glaze uses uppercase.
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    if (encoded[i] != '\\' || i + 1 >= encoded.size()) continue;
    if (encoded[i + 1] == 'u' && encoded.size() - i >= 6) {
      for (std::size_t j = i + 2; j < i + 6; ++j)
        if (encoded[j] >= 'A' && encoded[j] <= 'F')
          encoded[j] = static_cast<char>(encoded[j] - 'A' + 'a');
      i += 5;
    } else
      ++i;
  }
  out += encoded;
  return true;
}
template <typename T>
bool write_value(std::string& out, const T& value) {
  if constexpr (Record<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... field) {
          (
              [&] {
                const auto& member = value.*(field.member);

                if (!first) out += ',';
                first = false;
                okay = write_string(out, field.key) && okay;
                out += ':';
                okay = write_value(out, member) && okay;
              }(),
              ...);
        },
        detail::Record<T>::fields);
    out += '}';
    return okay;
  } else if constexpr (Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && write_string(out, name);
  } else if constexpr (std::is_same_v<T, std::string>) {
    return write_string(out, value);
  } else if constexpr (std::is_same_v<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else {
    std::array<char, 20> digits{};
    const auto result =
        std::to_chars(digits.data(), digits.data() + digits.size(), value);
    if (result.ec != std::errc{}) return false;
    out.append(digits.data(),
               static_cast<std::size_t>(result.ptr - digits.data()));
    return true;
  }
}
template <typename T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return invalid;
  glz::skip skipped{};
  if (glz::read<strict>(skipped, out)) return invalid;
  return out;
}
template <typename T>
bool shape(const T& value) {
  if constexpr (Record<T>) {
    return std::apply(
        [&](const auto&... field) {
          return (shape(value.*(field.member)) && ...);
        },
        detail::Record<T>::fields);
  } else if constexpr (Optional<T>::value)
    return !value || shape(*value);
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else if constexpr (std::is_same_v<T, std::uint64_t>)
    return value <= 1'000'000'000'000'000'000ULL;
  else if constexpr (std::is_same_v<T, std::int64_t>)
    return value >= -1'000'000'000'000LL &&
           value <= 1'000'000'000'000'000'000LL;
  else
    return true;
}

}  // namespace
std::string_view label(ContractSchema value) noexcept {
  switch (value) {
    case ContractSchema::V2:
      return "akavion.qualification-contract.v2";
  }
  return {};
}
std::string_view label(SummarySchema value) noexcept {
  switch (value) {
    case SummarySchema::V1:
      return "akavion.qualification-summary.v1";
  }
  return {};
}
std::string_view label(Bundle value) noexcept {
  switch (value) {
    case Bundle::ControlsOnly:
      return "controls_only";
    case Bundle::RescoreFusion:
      return "rescore_fusion";
    case Bundle::RowPacking:
      return "row_packing";
    case Bundle::Composed:
      return "composed";
  }
  return {};
}
std::string_view label(Method value) noexcept {
  switch (value) {
    case Method::DeterministicReplay:
      return "deterministic_replay";
    case Method::NativeFloor:
      return "native_floor";
    case Method::Bitwise:
      return "bitwise";
  }
  return {};
}
std::string_view label(FactoryReexecution value) noexcept {
  switch (value) {
    case FactoryReexecution::Acknowledged:
      return "acknowledged";
  }
  return {};
}
std::string_view label(Exposure value) noexcept {
  switch (value) {
    case Exposure::PrivateEngineeringReport:
      return "private_engineering_report";
  }
  return {};
}
std::string_view label(ImplementationValidation value) noexcept {
  switch (value) {
    case ImplementationValidation::CpuTestedOnly:
      return "cpu_tested_only";
  }
  return {};
}
std::string_view label(CandidatePathValidation value) noexcept {
  switch (value) {
    case CandidatePathValidation::NotExercised:
      return "not_exercised";
    case CandidatePathValidation::UnvalidatedCudaVllm:
      return "unvalidated_cuda_vllm";
  }
  return {};
}
std::string_view label(Evidence value) noexcept {
  switch (value) {
    case Evidence::FixedWorkReplayObserved:
      return "fixed_work_replay_observed";
  }
  return {};
}
std::string_view label(Integrity value) noexcept {
  switch (value) {
    case Integrity::RecordLevelNotTensorRecomputed:
      return "record_level_not_tensor_recomputed";
  }
  return {};
}
std::string_view label(Region value) noexcept {
  switch (value) {
    case Region::LocalFixedWorkUpdateRegion:
      return "local_fixed_work_update_region";
  }
  return {};
}
std::string_view label(Generation value) noexcept {
  switch (value) {
    case Generation::RecordedTokensNotReexecuted:
      return "recorded_tokens_not_reexecuted";
  }
  return {};
}
std::string_view label(Rewards value) noexcept {
  switch (value) {
    case Rewards::AdvantagesRecordedRewardsNotReexecuted:
      return "advantages_recorded_rewards_not_reexecuted";
  }
  return {};
}
std::string_view label(RolloutHook value) noexcept {
  switch (value) {
    case RolloutHook::NotExercisedByReplay:
      return "not_exercised_by_replay";
  }
  return {};
}
std::string_view label(NotEvaluated value) noexcept {
  switch (value) {
    case NotEvaluated::NotEvaluated:
      return "not_evaluated";
  }
  return {};
}
std::string_view label(WeightSync value) noexcept {
  switch (value) {
    case WeightSync::PeftMergeUnmergeMirrorOnlyNoEngineSync:
      return "peft_merge_unmerge_mirror_only_no_engine_sync";
    case WeightSync::PeftOutOfPlaceMirrorOnlyNoEngineSync:
      return "peft_out_of_place_mirror_only_no_engine_sync";
  }
  return {};
}
std::string_view label(Verdict value) noexcept {
  switch (value) {
    case Verdict::NotApplicable:
      return "not_applicable";
    case Verdict::InvalidControls:
      return "invalid_controls";
    case Verdict::ControlsValid:
      return "controls_valid";
    case Verdict::InsufficientCoverage:
      return "insufficient_coverage";
    case Verdict::CandidateNondeterministic:
      return "candidate_nondeterministic";
    case Verdict::UnmeasuredStateDrift:
      return "unmeasured_state_drift";
    case Verdict::OutOfDeclaredBound:
      return "out_of_declared_bound";
    case Verdict::BitwiseEqual:
      return "bitwise_equal";
    case Verdict::WithinDeclaredBound:
      return "within_declared_bound";
  }
  return {};
}
std::string_view label(Reason value) noexcept {
  switch (value) {
    case Reason::None:
      return "none";
    case Reason::NoEngineMismatchCorrection:
      return "no_engine_mismatch_correction";
    case Reason::CandidateGuardNotApplicable:
      return "candidate_guard_not_applicable";
    case Reason::ReferenceFidelity:
      return "reference_fidelity";
    case Reason::VacuousUpdate:
      return "vacuous_update";
    case Reason::RepeatNotBitwise:
      return "repeat_not_bitwise";
    case Reason::PermutationMovedNoRows:
      return "permutation_moved_no_rows";
    case Reason::ControlStatisticUndefined:
      return "control_statistic_undefined";
    case Reason::ControlScalarMismatch:
      return "control_scalar_mismatch";
    case Reason::UnexpectedFrozenChange:
      return "unexpected_frozen_change";
    case Reason::BoundAdmitsNoUpdate:
      return "bound_admits_no_update";
    case Reason::TimedBaselineNonfinite:
      return "timed_baseline_nonfinite";
    case Reason::FusionNotExercised:
      return "fusion_not_exercised";
    case Reason::MicrostepCoverage:
      return "microstep_coverage";
    case Reason::PackingNotExercised:
      return "packing_not_exercised";
    case Reason::NoMeasuredPacking:
      return "no_measured_packing";
    case Reason::ProbeNotExercisedOrFailed:
      return "probe_not_exercised_or_failed";
    case Reason::OrdinaryWindowUnsupported:
      return "ordinary_window_unsupported";
    case Reason::ComposedNotExercised:
      return "composed_not_exercised";
    case Reason::RowCoverage:
      return "row_coverage";
    case Reason::CandidateNondeterministic:
      return "candidate_nondeterministic";
    case Reason::UnmeasuredStateDrift:
      return "unmeasured_state_drift";
    case Reason::CandidateNonfinite:
      return "candidate_nonfinite";
    case Reason::CandidateScalarMismatch:
      return "candidate_scalar_mismatch";
    case Reason::TimedCandidateNonfinite:
      return "timed_candidate_nonfinite";
    case Reason::NotBitwise:
      return "not_bitwise";
    case Reason::ExceedsDeclaredBound:
      return "exceeds_declared_bound";
  }
  return {};
}
std::string_view label(ApplicabilityStatus value) noexcept {
  switch (value) {
    case ApplicabilityStatus::Applicable:
      return "applicable";
    case ApplicabilityStatus::NotApplicable:
      return "not_applicable";
  }
  return {};
}
std::string_view label(Coverage value) noexcept {
  switch (value) {
    case Coverage::Observed:
      return "observed";
    case Coverage::InsufficientCoverage:
      return "insufficient_coverage";
  }
  return {};
}
std::string_view label(FiniteBackward value) noexcept {
  switch (value) {
    case FiniteBackward::SampledByProbeNotProved:
      return "sampled_by_probe_not_proved";
    case FiniteBackward::NotApplicable:
      return "not_applicable";
  }
  return {};
}
std::string_view label(TimingStatus value) noexcept {
  switch (value) {
    case TimingStatus::NotRequested:
      return "not_requested";
    case TimingStatus::Measured:
      return "measured";
    case TimingStatus::NotReportedVerdictNotPositive:
      return "not_reported_verdict_not_positive";
    case TimingStatus::OutOfRange:
      return "out_of_range";
  }
  return {};
}
std::string_view label(Statistic value) noexcept {
  switch (value) {
    case Statistic::EmpiricalPairedNotConfidenceInterval:
      return "empirical_paired_not_confidence_interval";
  }
  return {};
}
std::string_view label(TimingRegion value) noexcept {
  switch (value) {
    case TimingRegion::PreludeMirrorUpdates:
      return "prelude_mirror_updates";
  }
  return {};
}
std::string_view label(Fence value) noexcept {
  switch (value) {
    case Fence::CudaWindowBoundaries:
      return "cuda_window_boundaries";
    case Fence::NoneCpu:
      return "none_cpu";
  }
  return {};
}
std::string_view label(ProfileCombination value) noexcept {
  switch (value) {
    case ProfileCombination::NotCombined:
      return "not_combined";
  }
  return {};
}
std::string_view label(DeviceOccupancy value) noexcept {
  switch (value) {
    case DeviceOccupancy::NotGpuTime:
      return "not_gpu_time";
  }
  return {};
}
std::string_view label(RawPrivateReplay value) noexcept {
  switch (value) {
    case RawPrivateReplay::PurgedAtRunEnd:
      return "purged_at_run_end";
    case RawPrivateReplay::RetainedByContract:
      return "retained_by_contract";
  }
  return {};
}
std::string_view label(TimingSchema value) noexcept {
  switch (value) {
    case TimingSchema::V1:
      return "akavion.qualification-timing.v1";
  }
  return {};
}
std::string_view label(DurationUnit value) noexcept {
  switch (value) {
    case DurationUnit::HostMonotonicNs:
      return "host_monotonic_ns";
  }
  return {};
}
std::string_view label(PairOrder value) noexcept {
  switch (value) {
    case PairOrder::BaselineFirst:
      return "baseline_first";
    case PairOrder::CandidateFirst:
      return "candidate_first";
  }
  return {};
}
template <>
std::expected<Numerics, Error> decode_value<Numerics>(std::string_view bytes) {
  return decode<Numerics>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Numerics>(
    const Numerics& value) {
  return serialize(value);
}
template <>
std::expected<Contract, Error> decode_value<Contract>(std::string_view bytes) {
  return decode<Contract>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Contract>(
    const Contract& value) {
  return serialize(value);
}
template <>
std::expected<PublicContract, Error> decode_value<PublicContract>(
    std::string_view bytes) {
  return decode<PublicContract>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<PublicContract>(
    const PublicContract& value) {
  return serialize(value);
}
template <>
std::expected<Scope, Error> decode_value<Scope>(std::string_view bytes) {
  return decode<Scope>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Scope>(const Scope& value) {
  return serialize(value);
}
template <>
std::expected<Applicability, Error> decode_value<Applicability>(
    std::string_view bytes) {
  return decode<Applicability>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Applicability>(
    const Applicability& value) {
  return serialize(value);
}
template <>
std::expected<Controls, Error> decode_value<Controls>(std::string_view bytes) {
  return decode<Controls>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Controls>(
    const Controls& value) {
  return serialize(value);
}
template <>
std::expected<Triple, Error> decode_value<Triple>(std::string_view bytes) {
  return decode<Triple>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Triple>(const Triple& value) {
  return serialize(value);
}
template <>
std::expected<Candidate, Error> decode_value<Candidate>(
    std::string_view bytes) {
  return decode<Candidate>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Candidate>(
    const Candidate& value) {
  return serialize(value);
}
template <>
std::expected<Timing, Error> decode_value<Timing>(std::string_view bytes) {
  return decode<Timing>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Timing>(const Timing& value) {
  return serialize(value);
}
template <>
std::expected<Cost, Error> decode_value<Cost>(std::string_view bytes) {
  return decode<Cost>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Cost>(const Cost& value) {
  return serialize(value);
}
template <>
std::expected<Cleanup, Error> decode_value<Cleanup>(std::string_view bytes) {
  return decode<Cleanup>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<Cleanup>(
    const Cleanup& value) {
  return serialize(value);
}
template <>
std::expected<Summary, Error> decode_value<Summary>(std::string_view bytes) {
  return decode<Summary>(bytes, 8192);
}
template <>
std::expected<std::string, Error> serialize_value<Summary>(
    const Summary& value) {
  return serialize(value);
}
template <>
std::expected<PairDuration, Error> decode_value<PairDuration>(
    std::string_view bytes) {
  return decode<PairDuration>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<PairDuration>(
    const PairDuration& value) {
  return serialize(value);
}
template <>
std::expected<PairDurations, Error> decode_value<PairDurations>(
    std::string_view bytes) {
  return decode<PairDurations>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<PairDurations>(
    const PairDurations& value) {
  return serialize(value);
}
template <>
std::expected<TimingEvidence, Error> decode_value<TimingEvidence>(
    std::string_view bytes) {
  return decode<TimingEvidence>(bytes, 4096);
}
template <>
std::expected<std::string, Error> serialize_value<TimingEvidence>(
    const TimingEvidence& value) {
  return serialize(value);
}
PublicContract public_contract(const Contract& c) {
  return {c.schema,
          c.bundle,
          c.experimental_opt_in,
          c.numerics,
          c.timing_pairs,
          c.warmup_steps,
          c.window_steps,
          c.factory_reexecution,
          c.retain_private_replay};
}
bool positive(Verdict v) noexcept {
  return v == Verdict::BitwiseEqual || v == Verdict::WithinDeclaredBound;
}
WeightSync weight_sync_for_engine(
    std::optional<profile::EngineWeightSync> mode) noexcept {
  return mode ? WeightSync::PeftOutOfPlaceMirrorOnlyNoEngineSync
              : WeightSync::PeftMergeUnmergeMirrorOnlyNoEngineSync;
}
std::expected<Contract, Error> Contract::parse(std::string_view bytes) {
  auto c = decode<Contract>(bytes, 4096);
  if (!c || !shape(*c) || !c->validate()) return invalid;
  return c;
}
std::expected<Summary, Error> Summary::parse(std::string_view bytes) {
  auto s = decode<Summary>(bytes, MAX_SUMMARY_BYTES);
  if (!s || !s->validate()) return invalid;
  return s;
}
std::expected<void, Error> Contract::validate() const {
  const auto& n = numerics;
  const bool okay =
      n.method == Method::Bitwise
          ? !n.floor_factor_milli && !n.allowance_ppb
          : n.floor_factor_milli && *n.floor_factor_milli >= 1000 &&
                *n.floor_factor_milli <= 10000 && n.allowance_ppb &&
                *n.allowance_ppb <= 100'000'000;
  if (label(schema).empty() || label(bundle).empty() ||
      label(n.method).empty() || label(factory_reexecution).empty() || !okay ||
      experimental_opt_in !=
          (bundle == Bundle::RowPacking || bundle == Bundle::Composed) ||
      warmup_steps < 1 || warmup_steps > 16 || window_steps < 1 ||
      window_steps > 64 || max_private_bytes < (1ULL << 20) ||
      max_private_bytes > (256ULL << 30) ||
      !(timing_pairs == 0 || (timing_pairs >= 3 && timing_pairs <= 8)) ||
      (bundle == Bundle::ControlsOnly && timing_pairs != 0))
    return invalid;
  return {};
}
namespace {
bool packing(Bundle b) {
  return b == Bundle::RowPacking || b == Bundle::Composed;
}
std::array<std::optional<std::uint64_t>, 3> values(const Triple& t) {
  return {t.params_e12, t.m1_e12, t.m2_e12};
}
bool complete(const Triple& t) {
  const auto v = values(t);
  return std::ranges::all_of(v, [](auto n) { return n.has_value(); });
}
bool lower_hex(std::string_view text, std::size_t length) {
  return text.size() == length && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool reason_family(Verdict v, Reason r) {
  using enum Reason;
  switch (v) {
    case Verdict::NotApplicable:
      return r == NoEngineMismatchCorrection ||
             r == CandidateGuardNotApplicable;
    case Verdict::InvalidControls:
      return r == ReferenceFidelity || r == VacuousUpdate ||
             r == RepeatNotBitwise || r == PermutationMovedNoRows ||
             r == ControlStatisticUndefined || r == ControlScalarMismatch ||
             r == UnexpectedFrozenChange || r == BoundAdmitsNoUpdate ||
             r == TimedBaselineNonfinite;
    case Verdict::ControlsValid:
    case Verdict::BitwiseEqual:
    case Verdict::WithinDeclaredBound:
      return r == None;
    case Verdict::InsufficientCoverage:
      return r == FusionNotExercised || r == MicrostepCoverage ||
             r == PackingNotExercised || r == NoMeasuredPacking ||
             r == ProbeNotExercisedOrFailed || r == OrdinaryWindowUnsupported ||
             r == ComposedNotExercised || r == RowCoverage;
    case Verdict::CandidateNondeterministic:
      return r == CandidateNondeterministic;
    case Verdict::UnmeasuredStateDrift:
      return r == UnmeasuredStateDrift;
    case Verdict::OutOfDeclaredBound:
      return r == CandidateNonfinite || r == CandidateScalarMismatch ||
             r == TimedCandidateNonfinite || r == NotBitwise ||
             r == ExceedsDeclaredBound;
  }
  return false;
}
}  // namespace
std::expected<void, Error> Summary::validate() const {
  // Bound all integer fields before arithmetic. This also checks forged enums.
  if (!shape(*this)) return invalid;
  const auto& c = contract;
  const Contract full{c.schema,
                      c.bundle,
                      c.experimental_opt_in,
                      c.numerics,
                      c.timing_pairs,
                      c.warmup_steps,
                      c.window_steps,
                      c.factory_reexecution,
                      1ULL << 20,
                      c.retain_private_replay};
  if (!full.validate()) return invalid;
  const bool na = verdict == Verdict::NotApplicable;
  const bool candidate_verdict = verdict != Verdict::NotApplicable &&
                                 verdict != Verdict::ControlsValid &&
                                 verdict != Verdict::InvalidControls;
  // Contract validation bounds every operand: <=23 workers, <=80 steps/worker.
  const std::uint64_t expected_workers =
      c.bundle == Bundle::ControlsOnly ? 5 : 7 + 2 * c.timing_pairs;
  const bool measured = timing.status == TimingStatus::Measured;
  const bool both_numbers =
      timing.median_pair_saving_ppm && timing.worst_pair_saving_ppm;
  const bool stats_ok =
      !both_numbers ||
      (*timing.median_pair_saving_ppm >= -1'000'000'000'000LL &&
       *timing.median_pair_saving_ppm <= 1'000'000 &&
       *timing.worst_pair_saving_ppm >= -1'000'000'000'000LL &&
       *timing.worst_pair_saving_ppm <= *timing.median_pair_saving_ppm);
  const bool accepted = positive(verdict) || verdict == Verdict::ControlsValid;
  const bool accepted_controls =
      controls && controls->permuted_rows_moved_min >= 1 &&
      (c.numerics.method == Method::NativeFloor ||
       (controls->reference_bitwise &&
        controls->reference_frozen_and_buffers_equal &&
        controls->repeat_bitwise));
  const bool accepted_bounds =
      c.numerics.method == Method::Bitwise || (bounds && [&] {
        const auto v = values(*bounds);
        return std::ranges::all_of(
            v, [](auto n) { return n && *n < 1'000'000'000'000ULL; });
      }());
  const bool accepted_candidate = !positive(verdict) || (candidate && [&] {
    for (const auto* t : {&candidate->a, &candidate->b}) {
      if (!complete(*t)) return false;
      const auto v = values(*t);
      if (c.numerics.method == Method::Bitwise) {
        if (!std::ranges::all_of(v, [](auto n) { return n == 0; }))
          return false;
      } else {
        if (!bounds) return false;
        const auto b = values(*bounds);
        for (const auto i : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
          // Shape caps bounds at 1e18, so the reference's saturating +2 cannot
          // overflow here. Display tolerance is not private verdict
          // recomputation.
          if (!v[i] || !b[i] || *v[i] > *b[i] + 2) return false;
        }
      }
    }
    return true;
  }());
  if (!reason_family(verdict, reason) ||
      (scope.weight_sync == WeightSync::PeftOutOfPlaceMirrorOnlyNoEngineSync &&
       (stack.runtime != profile::Runtime::V080 ||
        stack.vllm != profile::VllmVersion::V0230 ||
        (controls && controls->frozen_drift_unmeasured))) ||
      (accepted && (!accepted_controls || !floors || !complete(*floors) ||
                    !accepted_bounds || !accepted_candidate)) ||
      !lower_hex(qualification_id, 32) || !lower_hex(profile_id, 32) ||
      created_at == 0 || runnable || stack.runtime == profile::Runtime::V030 ||
      cleanup.secure_erase ||
      cleanup.forwarded_signal != profile::ForwardedSignal::None ||
      cleanup.raw_private_replay != (c.retain_private_replay
                                         ? RawPrivateReplay::RetainedByContract
                                         : RawPrivateReplay::PurgedAtRunEnd) ||
      cost.planned_workers != expected_workers ||
      cost.executed_workers != (na ? 1 : expected_workers) ||
      cost.factory_builds != cost.executed_workers ||
      cleanup.kill_attempted_workers != cost.executed_workers ||
      cleanup.term_attempted_workers > cost.executed_workers ||
      cost.optimizer_steps !=
          (na ? 0 : expected_workers * (c.warmup_steps + c.window_steps)) ||
      candidate.has_value() != candidate_verdict ||
      controls.has_value() == na || floors.has_value() == na ||
      bounds.has_value() != (!na && c.numerics.method != Method::Bitwise) ||
      (na && (c.bundle == Bundle::ControlsOnly ||
              applicability.status != ApplicabilityStatus::NotApplicable ||
              applicability.reason != reason)) ||
      (!na && (applicability.status != ApplicabilityStatus::Applicable ||
               applicability.reason != Reason::None)) ||
      (verdict == Verdict::ControlsValid) !=
          (c.bundle == Bundle::ControlsOnly &&
           verdict != Verdict::InvalidControls) ||
      (candidate_verdict && c.bundle == Bundle::ControlsOnly) ||
      candidate_path_validation !=
          (candidate_verdict ? CandidatePathValidation::UnvalidatedCudaVllm
                             : CandidatePathValidation::NotExercised) ||
      (positive(verdict) &&
       (!candidate || candidate->coverage != Coverage::Observed ||
        (!candidate->repeatable &&
         c.numerics.method != Method::NativeFloor))) ||
      timing.pairs != c.timing_pairs || !stats_ok || measured != both_numbers ||
      (!measured &&
       (timing.median_pair_saving_ppm || timing.worst_pair_saving_ppm)) ||
      (c.timing_pairs == 0 && timing.status != TimingStatus::NotRequested) ||
      (c.timing_pairs > 0 && !positive(verdict) &&
       timing.status != TimingStatus::NotReportedVerdictNotPositive) ||
      (c.timing_pairs > 0 && positive(verdict) &&
       timing.status != TimingStatus::Measured &&
       timing.status != TimingStatus::OutOfRange) ||
      (verdict == Verdict::BitwiseEqual &&
       c.numerics.method != Method::Bitwise) ||
      (verdict == Verdict::WithinDeclaredBound &&
       c.numerics.method == Method::Bitwise) ||
      (reason == Reason::NotBitwise && c.numerics.method != Method::Bitwise) ||
      (reason == Reason::ExceedsDeclaredBound &&
       c.numerics.method == Method::Bitwise) ||
      (verdict == Verdict::CandidateNondeterministic &&
       c.numerics.method == Method::NativeFloor) ||
      (candidate &&
       ((candidate->coverage == Coverage::InsufficientCoverage) !=
            (verdict == Verdict::InsufficientCoverage) ||
        (verdict == Verdict::CandidateNondeterministic &&
         candidate->repeatable) ||
        (c.numerics.method != Method::NativeFloor &&
         verdict != Verdict::InsufficientCoverage &&
         verdict != Verdict::CandidateNondeterministic &&
         !candidate->repeatable) ||
        (verdict == Verdict::BitwiseEqual &&
         (!candidate->bitwise_a || !candidate->bitwise_b)) ||
        (candidate->measured_packed_windows_min &&
         (*candidate->measured_packed_windows_min > c.window_steps ||
          (positive(verdict) &&
           *candidate->measured_packed_windows_min == 0))) ||
        candidate->finite_backward !=
            (packing(c.bundle) ? FiniteBackward::SampledByProbeNotProved
                               : FiniteBackward::NotApplicable) ||
        candidate->measured_packed_windows_min.has_value() !=
            packing(c.bundle))) ||
      device.visible_devices > 1024 ||
      (device.kind == profile::DeviceKind::Cuda &&
       (device.visible_devices == 0 ||
        device.cuda_model == profile::CudaModel::NotApplicable)) ||
      (device.kind == profile::DeviceKind::Cpu &&
       (device.visible_devices != 0 ||
        device.cuda_model != profile::CudaModel::NotApplicable)) ||
      timing.fence != (device.kind == profile::DeviceKind::Cpu
                           ? Fence::NoneCpu
                           : Fence::CudaWindowBoundaries))
    return invalid;
  return {};
}
std::optional<std::int64_t> pair_saving_ppm(std::uint64_t b, std::uint64_t c,
                                            std::uint64_t deadline) noexcept {
  if (b == 0 || c == 0 ||
      deadline > std::numeric_limits<std::uint64_t>::max() / 1'000'000'000ULL)
    return std::nullopt;
  const auto limit = deadline * 1'000'000'000ULL;
  if (b > limit || c > limit) return std::nullopt;
  // Approved Clang integer extension, isolated to the pure rational helper.
  // The largest intermediate is (2^64-1)*1e6 + (2^64-1), below 2^85.
  // No signed overflow or floating conversion; negative division uses ceil of
  // its magnitude to preserve Rust div_euclid/floor for non-integral results.
  __extension__ using Wide = unsigned __int128;
  if (b >= c)
    return static_cast<std::int64_t>((static_cast<Wide>(b - c) * 1'000'000) /
                                     b);
  const Wide magnitude = (static_cast<Wide>(c - b) * 1'000'000 + b - 1) / b;
  if (magnitude > 1'000'000'000'000ULL) return std::nullopt;
  return -static_cast<std::int64_t>(magnitude);
}
std::expected<BoundTiming, Error> parse_bound(
    std::string_view timing, std::string_view exact_summary_bytes) {
  if (timing.size() > MAX_TIMING_BYTES) return invalid;
  auto s = Summary::parse(exact_summary_bytes);
  if (!s) return invalid;
  auto e = decode<TimingEvidence>(timing, MAX_TIMING_BYTES);
  if (!e || !shape(*e)) return invalid;
  if (e->deadline_seconds < 1 || e->deadline_seconds > 86400 ||
      e->qualification_id != s->qualification_id ||
      !lower_hex(e->summary_sha256, 64) || e->status != s->timing.status)
    return invalid;
  const auto digest = crypto::sha256(
      {reinterpret_cast<const std::uint8_t*>(exact_summary_bytes.data()),
       exact_summary_bytes.size()});
  if (!digest) return invalid;
  const auto hex = crypto::lower_hex(*digest);
  if (!hex || *hex != e->summary_sha256) return invalid;
  const auto& p = e->pairs;
  const std::array slots{&p.p0, &p.p1, &p.p2, &p.p3,
                         &p.p4, &p.p5, &p.p6, &p.p7};
  const bool measured = e->status == TimingStatus::Measured;
  const auto limit = e->deadline_seconds * 1'000'000'000ULL;
  std::uint64_t total = 0;
  std::array<PairDuration, 8> pairs{};
  std::array<std::int64_t, 8> savings{};
  std::size_t count = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto& slot = *slots[i];
    if (slot.has_value() != (measured && i < s->timing.pairs)) return invalid;
    if (!slot) continue;
    const auto& pair = *slot;
    if (pair.order !=
        (i % 2 == 0 ? PairOrder::BaselineFirst : PairOrder::CandidateFirst))
      return invalid;
    const auto saving = pair_saving_ppm(pair.baseline_ns, pair.candidate_ns,
                                        e->deadline_seconds);
    if (!saving) return invalid;
    // Checked accumulation enforces the single aggregate deadline budget, so
    // every intermediate fits u64; no wider total arithmetic is needed.
    for (const auto duration : {pair.baseline_ns, pair.candidate_ns}) {
      if (duration > limit - total) return invalid;
      total += duration;
    }
    pairs[count] = pair;
    savings[count++] = *saving;
  }
  if (measured) {
    if (count < 3 || count > 8) return invalid;
    std::sort(savings.begin(),
              savings.begin() + static_cast<std::ptrdiff_t>(count));
    if (s->timing.median_pair_saving_ppm != savings[(count - 1) / 2] ||
        s->timing.worst_pair_saving_ppm != savings[0])
      return invalid;
  }
  return BoundTiming(std::move(*s), e->deadline_seconds, pairs, count);
}
}  // namespace akavion::protocol::qualification
