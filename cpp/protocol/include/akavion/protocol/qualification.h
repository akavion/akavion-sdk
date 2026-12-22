#pragma once
#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "akavion/protocol/profile.h"
namespace akavion::protocol::qualification {
// Owned, mutable wire DTOs are untrusted. No record grants execution authority.
// C++ enum casts can forge values; decoding/writing/validation fail closed.
inline constexpr std::size_t MAX_SUMMARY_BYTES = 8192;
inline constexpr std::size_t MAX_TIMING_BYTES = 4096;
enum class ContractSchema : std::uint8_t { V2 };
[[nodiscard]] std::string_view label(ContractSchema value) noexcept;
enum class SummarySchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(SummarySchema value) noexcept;
enum class Bundle : std::uint8_t {
  ControlsOnly,
  RescoreFusion,
  RowPacking,
  Composed
};
[[nodiscard]] std::string_view label(Bundle value) noexcept;
enum class Method : std::uint8_t { DeterministicReplay, NativeFloor, Bitwise };
[[nodiscard]] std::string_view label(Method value) noexcept;
enum class FactoryReexecution : std::uint8_t { Acknowledged };
[[nodiscard]] std::string_view label(FactoryReexecution value) noexcept;
enum class Exposure : std::uint8_t { PrivateEngineeringReport };
[[nodiscard]] std::string_view label(Exposure value) noexcept;
enum class ImplementationValidation : std::uint8_t { CpuTestedOnly };
[[nodiscard]] std::string_view label(ImplementationValidation value) noexcept;
enum class CandidatePathValidation : std::uint8_t {
  NotExercised,
  UnvalidatedCudaVllm
};
[[nodiscard]] std::string_view label(CandidatePathValidation value) noexcept;
enum class Evidence : std::uint8_t { FixedWorkReplayObserved };
[[nodiscard]] std::string_view label(Evidence value) noexcept;
enum class Integrity : std::uint8_t { RecordLevelNotTensorRecomputed };
[[nodiscard]] std::string_view label(Integrity value) noexcept;
enum class Region : std::uint8_t { LocalFixedWorkUpdateRegion };
[[nodiscard]] std::string_view label(Region value) noexcept;
enum class Generation : std::uint8_t { RecordedTokensNotReexecuted };
[[nodiscard]] std::string_view label(Generation value) noexcept;
enum class Rewards : std::uint8_t { AdvantagesRecordedRewardsNotReexecuted };
[[nodiscard]] std::string_view label(Rewards value) noexcept;
enum class RolloutHook : std::uint8_t { NotExercisedByReplay };
[[nodiscard]] std::string_view label(RolloutHook value) noexcept;
enum class NotEvaluated : std::uint8_t { NotEvaluated };
[[nodiscard]] std::string_view label(NotEvaluated value) noexcept;
enum class WeightSync : std::uint8_t {
  PeftMergeUnmergeMirrorOnlyNoEngineSync,
  PeftOutOfPlaceMirrorOnlyNoEngineSync
};
[[nodiscard]] std::string_view label(WeightSync value) noexcept;
enum class Verdict : std::uint8_t {
  NotApplicable,
  InvalidControls,
  ControlsValid,
  InsufficientCoverage,
  CandidateNondeterministic,
  UnmeasuredStateDrift,
  OutOfDeclaredBound,
  BitwiseEqual,
  WithinDeclaredBound
};
[[nodiscard]] std::string_view label(Verdict value) noexcept;
enum class Reason : std::uint8_t {
  None,
  NoEngineMismatchCorrection,
  CandidateGuardNotApplicable,
  ReferenceFidelity,
  VacuousUpdate,
  RepeatNotBitwise,
  PermutationMovedNoRows,
  ControlStatisticUndefined,
  ControlScalarMismatch,
  UnexpectedFrozenChange,
  BoundAdmitsNoUpdate,
  TimedBaselineNonfinite,
  FusionNotExercised,
  MicrostepCoverage,
  PackingNotExercised,
  NoMeasuredPacking,
  ProbeNotExercisedOrFailed,
  OrdinaryWindowUnsupported,
  ComposedNotExercised,
  RowCoverage,
  CandidateNondeterministic,
  UnmeasuredStateDrift,
  CandidateNonfinite,
  CandidateScalarMismatch,
  TimedCandidateNonfinite,
  NotBitwise,
  ExceedsDeclaredBound
};
[[nodiscard]] std::string_view label(Reason value) noexcept;
enum class ApplicabilityStatus : std::uint8_t { Applicable, NotApplicable };
[[nodiscard]] std::string_view label(ApplicabilityStatus value) noexcept;
enum class Coverage : std::uint8_t { Observed, InsufficientCoverage };
[[nodiscard]] std::string_view label(Coverage value) noexcept;
enum class FiniteBackward : std::uint8_t {
  SampledByProbeNotProved,
  NotApplicable
};
[[nodiscard]] std::string_view label(FiniteBackward value) noexcept;
enum class TimingStatus : std::uint8_t {
  NotRequested,
  Measured,
  NotReportedVerdictNotPositive,
  OutOfRange
};
[[nodiscard]] std::string_view label(TimingStatus value) noexcept;
enum class Statistic : std::uint8_t { EmpiricalPairedNotConfidenceInterval };
[[nodiscard]] std::string_view label(Statistic value) noexcept;
enum class TimingRegion : std::uint8_t { PreludeMirrorUpdates };
[[nodiscard]] std::string_view label(TimingRegion value) noexcept;
enum class Fence : std::uint8_t { CudaWindowBoundaries, NoneCpu };
[[nodiscard]] std::string_view label(Fence value) noexcept;
enum class ProfileCombination : std::uint8_t { NotCombined };
[[nodiscard]] std::string_view label(ProfileCombination value) noexcept;
enum class DeviceOccupancy : std::uint8_t { NotGpuTime };
[[nodiscard]] std::string_view label(DeviceOccupancy value) noexcept;
enum class RawPrivateReplay : std::uint8_t {
  PurgedAtRunEnd,
  RetainedByContract
};
[[nodiscard]] std::string_view label(RawPrivateReplay value) noexcept;
enum class TimingSchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(TimingSchema value) noexcept;
enum class DurationUnit : std::uint8_t { HostMonotonicNs };
[[nodiscard]] std::string_view label(DurationUnit value) noexcept;
enum class PairOrder : std::uint8_t { BaselineFirst, CandidateFirst };
[[nodiscard]] std::string_view label(PairOrder value) noexcept;
struct Numerics {
  Method method{};
  std::optional<std::uint64_t> floor_factor_milli{};
  std::optional<std::uint64_t> allowance_ppb{};
  bool operator==(const Numerics&) const = default;
};
struct Contract {
  ContractSchema schema{};
  Bundle bundle{};
  bool experimental_opt_in{};
  Numerics numerics{};
  std::uint64_t timing_pairs{};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  FactoryReexecution factory_reexecution{};
  std::uint64_t max_private_bytes{};
  bool retain_private_replay{};
  [[nodiscard]] static std::expected<Contract, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  bool operator==(const Contract&) const = default;
};
struct PublicContract {
  ContractSchema schema{};
  Bundle bundle{};
  bool experimental_opt_in{};
  Numerics numerics{};
  std::uint64_t timing_pairs{};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  FactoryReexecution factory_reexecution{};
  bool retain_private_replay{};
  bool operator==(const PublicContract&) const = default;
};
struct Scope {
  Region region{};
  Generation generation{};
  Rewards rewards{};
  RolloutHook rollout_hook{};
  NotEvaluated long_horizon{};
  NotEvaluated outcome{};
  WeightSync weight_sync{};
  bool operator==(const Scope&) const = default;
};
struct Applicability {
  ApplicabilityStatus status{};
  Reason reason{};
  bool operator==(const Applicability&) const = default;
};
struct Controls {
  bool reference_bitwise{};
  bool reference_frozen_and_buffers_equal{};
  bool repeat_bitwise{};
  std::uint64_t permuted_rows_moved_min{};
  bool frozen_drift_unmeasured{};
  bool operator==(const Controls&) const = default;
};
struct Triple {
  std::optional<std::uint64_t> params_e12{};
  std::optional<std::uint64_t> m1_e12{};
  std::optional<std::uint64_t> m2_e12{};
  bool operator==(const Triple&) const = default;
};
struct Candidate {
  Triple a{};
  Triple b{};
  bool bitwise_a{};
  bool bitwise_b{};
  bool repeatable{};
  Coverage coverage{};
  std::optional<std::uint64_t> measured_packed_windows_min{};
  FiniteBackward finite_backward{};
  bool operator==(const Candidate&) const = default;
};
struct Timing {
  TimingStatus status{};
  std::uint64_t pairs{};
  std::optional<std::int64_t> median_pair_saving_ppm{};
  std::optional<std::int64_t> worst_pair_saving_ppm{};
  Statistic statistic{};
  TimingRegion region{};
  profile::Clock clock{};
  Fence fence{};
  profile::GpuTime gpu_time{};
  ProfileCombination profile_combination{};
  bool operator==(const Timing&) const = default;
};
struct Cost {
  std::uint64_t planned_workers{};
  std::uint64_t executed_workers{};
  std::uint64_t factory_builds{};
  std::uint64_t optimizer_steps{};
  std::uint64_t run_wall_us{};
  std::uint64_t child_wall_us_total{};
  DeviceOccupancy device_occupancy{};
  bool operator==(const Cost&) const = default;
};
struct Cleanup {
  profile::CleanupScope scope{};
  std::uint64_t kill_attempted_workers{};
  std::uint64_t term_attempted_workers{};
  profile::ForwardedSignal forwarded_signal{};
  RawPrivateReplay raw_private_replay{};
  bool secure_erase{};
  bool operator==(const Cleanup&) const = default;
};
struct Summary {
  SummarySchema schema{};
  std::string qualification_id{};
  std::string profile_id{};
  std::uint64_t created_at{};
  profile::Source source{};
  profile::Attestation attestation{};
  Evidence evidence{};
  Exposure exposure{};
  bool runnable{};
  ImplementationValidation implementation_validation{};
  CandidatePathValidation candidate_path_validation{};
  Integrity integrity{};
  profile::Framework framework{};
  profile::Stack stack{};
  profile::Device device{};
  PublicContract contract{};
  Scope scope{};
  Verdict verdict{};
  Reason reason{};
  Applicability applicability{};
  std::optional<Controls> controls{};
  std::optional<Triple> floors{};
  std::optional<Triple> bounds{};
  std::optional<Candidate> candidate{};
  Timing timing{};
  Cost cost{};
  Cleanup cleanup{};
  [[nodiscard]] static std::expected<Summary, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  bool operator==(const Summary&) const = default;
};
struct PairDuration {
  PairOrder order{};
  std::uint64_t baseline_ns{};
  std::uint64_t candidate_ns{};
  bool operator==(const PairDuration&) const = default;
};
struct PairDurations {
  std::optional<PairDuration> p0{};
  std::optional<PairDuration> p1{};
  std::optional<PairDuration> p2{};
  std::optional<PairDuration> p3{};
  std::optional<PairDuration> p4{};
  std::optional<PairDuration> p5{};
  std::optional<PairDuration> p6{};
  std::optional<PairDuration> p7{};
  bool operator==(const PairDurations&) const = default;
};
struct TimingEvidence {
  TimingSchema schema{};
  std::string qualification_id{};
  std::string summary_sha256{};
  TimingStatus status{};
  DurationUnit unit{};
  std::uint64_t deadline_seconds{};
  PairDurations pairs{};
  bool operator==(const TimingEvidence&) const = default;
};
// PublicContract projection has no inherent parser/validator in the Rust API.
[[nodiscard]] PublicContract public_contract(const Contract& value);
[[nodiscard]] bool positive(Verdict value) noexcept;
// Requires a valid EngineWeightSync enumerator. This projection checks only
// optional presence: a forged engaged enum also maps to out-of-place. Decoding,
// writing and validation reject forged values; this helper is not validation.
[[nodiscard]] WeightSync weight_sync_for_engine(
    std::optional<profile::EngineWeightSync> mode) noexcept;
// Bounded object-form subset of derived serde decoding, independent of semantic
// validation. Positional and unbounded generic serde encodings are not ported.
// All fields, including every nullable member, must occur exactly once.
template <typename T>
std::expected<T, Error> decode_value(std::string_view bytes) = delete;
template <typename T>
std::expected<std::string, Error> serialize_value(const T& value) = delete;
template <>
[[nodiscard]] std::expected<Numerics, Error> decode_value<Numerics>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Numerics>(
    const Numerics& value);
template <>
[[nodiscard]] std::expected<Contract, Error> decode_value<Contract>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Contract>(
    const Contract& value);
template <>
[[nodiscard]] std::expected<PublicContract, Error> decode_value<PublicContract>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<PublicContract>(
    const PublicContract& value);
template <>
[[nodiscard]] std::expected<Scope, Error> decode_value<Scope>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Scope>(
    const Scope& value);
template <>
[[nodiscard]] std::expected<Applicability, Error> decode_value<Applicability>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Applicability>(
    const Applicability& value);
template <>
[[nodiscard]] std::expected<Controls, Error> decode_value<Controls>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Controls>(
    const Controls& value);
template <>
[[nodiscard]] std::expected<Triple, Error> decode_value<Triple>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Triple>(
    const Triple& value);
template <>
[[nodiscard]] std::expected<Candidate, Error> decode_value<Candidate>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Candidate>(
    const Candidate& value);
template <>
[[nodiscard]] std::expected<Timing, Error> decode_value<Timing>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Timing>(
    const Timing& value);
template <>
[[nodiscard]] std::expected<Cost, Error> decode_value<Cost>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Cost>(
    const Cost& value);
template <>
[[nodiscard]] std::expected<Cleanup, Error> decode_value<Cleanup>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Cleanup>(
    const Cleanup& value);
template <>
[[nodiscard]] std::expected<Summary, Error> decode_value<Summary>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<Summary>(
    const Summary& value);
template <>
[[nodiscard]] std::expected<PairDuration, Error> decode_value<PairDuration>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<PairDuration>(
    const PairDuration& value);
template <>
[[nodiscard]] std::expected<PairDurations, Error> decode_value<PairDurations>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<PairDurations>(
    const PairDurations& value);
template <>
[[nodiscard]] std::expected<TimingEvidence, Error> decode_value<TimingEvidence>(
    std::string_view bytes);
template <>
[[nodiscard]] std::expected<std::string, Error> serialize_value<TimingEvidence>(
    const TimingEvidence& value);
// Owns checked state; only parse_bound can construct a fresh instance. Copying
// preserves independent owned state. After moving, only destruction/assignment
// is supported on the source. Const references and spans borrow this object:
// they expire on destruction, move or assignment; span indexing is unchecked.
// No authentication, wall-clock freshness or execution permission is asserted.
class BoundTiming {
 public:
  BoundTiming(const BoundTiming&) = default;
  BoundTiming& operator=(const BoundTiming&) = default;
  BoundTiming(BoundTiming&&) noexcept = default;
  BoundTiming& operator=(BoundTiming&&) noexcept = default;
  [[nodiscard]] const Summary& summary() const noexcept { return summary_; }
  [[nodiscard]] std::span<const PairDuration> pairs() const noexcept {
    return {pairs_.data(), pair_count_};
  }
  [[nodiscard]] std::uint64_t deadline_seconds() const noexcept {
    return deadline_;
  }

 private:
  friend std::expected<BoundTiming, Error> parse_bound(std::string_view,
                                                       std::string_view);
  BoundTiming(Summary summary, std::uint64_t deadline,
              std::array<PairDuration, 8> pairs, std::size_t count)
      : summary_(std::move(summary)),
        pairs_(pairs),
        pair_count_(count),
        deadline_(deadline) {}
  Summary summary_;
  std::array<PairDuration, 8> pairs_;
  std::size_t pair_count_;
  std::uint64_t deadline_;
};
// All-u64 pure integer formula. Deadline multiplication overflow refuses even
// tiny durations; the helper deliberately has no 86400-second sidecar cap.
[[nodiscard]] std::optional<std::int64_t> pair_saving_ppm(
    std::uint64_t baseline, std::uint64_t candidate,
    std::uint64_t deadline) noexcept;
// Timing length is checked before independent summary parsing. All failures,
// including checked OpenSSL failures and hash mismatches, are InvalidArtifact.
[[nodiscard]] std::expected<BoundTiming, Error> parse_bound(
    std::string_view timing, std::string_view exact_summary_bytes);
}  // namespace akavion::protocol::qualification
