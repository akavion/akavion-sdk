// Private closed record metadata. There is deliberately no omission facility:
// all members, including std::optional members, are required on every path.
#pragma once
#include <array>
#include <tuple>

#include "akavion/protocol/qualification.h"
namespace akavion::protocol::qualification::detail {
template <typename T, typename M>
struct Field {
  std::string_view key;
  M T::* member;
};
template <typename T>
struct Record;
template <typename T>
struct Enum;
template <>
struct Record<Numerics> {
  using T = Numerics;
  static constexpr auto fields =
      std::tuple{Field{"method", &T::method},
                 Field{"floor_factor_milli", &T::floor_factor_milli},
                 Field{"allowance_ppb", &T::allowance_ppb}};
};
template <>
struct Record<Contract> {
  using T = Contract;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"bundle", &T::bundle},
                 Field{"experimental_opt_in", &T::experimental_opt_in},
                 Field{"numerics", &T::numerics},
                 Field{"timing_pairs", &T::timing_pairs},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"factory_reexecution", &T::factory_reexecution},
                 Field{"max_private_bytes", &T::max_private_bytes},
                 Field{"retain_private_replay", &T::retain_private_replay}};
};
template <>
struct Record<PublicContract> {
  using T = PublicContract;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"bundle", &T::bundle},
                 Field{"experimental_opt_in", &T::experimental_opt_in},
                 Field{"numerics", &T::numerics},
                 Field{"timing_pairs", &T::timing_pairs},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"factory_reexecution", &T::factory_reexecution},
                 Field{"retain_private_replay", &T::retain_private_replay}};
};
template <>
struct Record<Scope> {
  using T = Scope;
  static constexpr auto fields =
      std::tuple{Field{"region", &T::region},
                 Field{"generation", &T::generation},
                 Field{"rewards", &T::rewards},
                 Field{"rollout_hook", &T::rollout_hook},
                 Field{"long_horizon", &T::long_horizon},
                 Field{"outcome", &T::outcome},
                 Field{"weight_sync", &T::weight_sync}};
};
template <>
struct Record<Applicability> {
  using T = Applicability;
  static constexpr auto fields =
      std::tuple{Field{"status", &T::status}, Field{"reason", &T::reason}};
};
template <>
struct Record<Controls> {
  using T = Controls;
  static constexpr auto fields =
      std::tuple{Field{"reference_bitwise", &T::reference_bitwise},
                 Field{"reference_frozen_and_buffers_equal",
                       &T::reference_frozen_and_buffers_equal},
                 Field{"repeat_bitwise", &T::repeat_bitwise},
                 Field{"permuted_rows_moved_min", &T::permuted_rows_moved_min},
                 Field{"frozen_drift_unmeasured", &T::frozen_drift_unmeasured}};
};
template <>
struct Record<Triple> {
  using T = Triple;
  static constexpr auto fields =
      std::tuple{Field{"params_e12", &T::params_e12},
                 Field{"m1_e12", &T::m1_e12}, Field{"m2_e12", &T::m2_e12}};
};
template <>
struct Record<Candidate> {
  using T = Candidate;
  static constexpr auto fields = std::tuple{
      Field{"a", &T::a},
      Field{"b", &T::b},
      Field{"bitwise_a", &T::bitwise_a},
      Field{"bitwise_b", &T::bitwise_b},
      Field{"repeatable", &T::repeatable},
      Field{"coverage", &T::coverage},
      Field{"measured_packed_windows_min", &T::measured_packed_windows_min},
      Field{"finite_backward", &T::finite_backward}};
};
template <>
struct Record<Timing> {
  using T = Timing;
  static constexpr auto fields =
      std::tuple{Field{"status", &T::status},
                 Field{"pairs", &T::pairs},
                 Field{"median_pair_saving_ppm", &T::median_pair_saving_ppm},
                 Field{"worst_pair_saving_ppm", &T::worst_pair_saving_ppm},
                 Field{"statistic", &T::statistic},
                 Field{"region", &T::region},
                 Field{"clock", &T::clock},
                 Field{"fence", &T::fence},
                 Field{"gpu_time", &T::gpu_time},
                 Field{"profile_combination", &T::profile_combination}};
};
template <>
struct Record<Cost> {
  using T = Cost;
  static constexpr auto fields =
      std::tuple{Field{"planned_workers", &T::planned_workers},
                 Field{"executed_workers", &T::executed_workers},
                 Field{"factory_builds", &T::factory_builds},
                 Field{"optimizer_steps", &T::optimizer_steps},
                 Field{"run_wall_us", &T::run_wall_us},
                 Field{"child_wall_us_total", &T::child_wall_us_total},
                 Field{"device_occupancy", &T::device_occupancy}};
};
template <>
struct Record<Cleanup> {
  using T = Cleanup;
  static constexpr auto fields =
      std::tuple{Field{"scope", &T::scope},
                 Field{"kill_attempted_workers", &T::kill_attempted_workers},
                 Field{"term_attempted_workers", &T::term_attempted_workers},
                 Field{"forwarded_signal", &T::forwarded_signal},
                 Field{"raw_private_replay", &T::raw_private_replay},
                 Field{"secure_erase", &T::secure_erase}};
};
template <>
struct Record<Summary> {
  using T = Summary;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"qualification_id", &T::qualification_id},
      Field{"profile_id", &T::profile_id},
      Field{"created_at", &T::created_at},
      Field{"source", &T::source},
      Field{"attestation", &T::attestation},
      Field{"evidence", &T::evidence},
      Field{"exposure", &T::exposure},
      Field{"runnable", &T::runnable},
      Field{"implementation_validation", &T::implementation_validation},
      Field{"candidate_path_validation", &T::candidate_path_validation},
      Field{"integrity", &T::integrity},
      Field{"framework", &T::framework},
      Field{"stack", &T::stack},
      Field{"device", &T::device},
      Field{"contract", &T::contract},
      Field{"scope", &T::scope},
      Field{"verdict", &T::verdict},
      Field{"reason", &T::reason},
      Field{"applicability", &T::applicability},
      Field{"controls", &T::controls},
      Field{"floors", &T::floors},
      Field{"bounds", &T::bounds},
      Field{"candidate", &T::candidate},
      Field{"timing", &T::timing},
      Field{"cost", &T::cost},
      Field{"cleanup", &T::cleanup}};
};
template <>
struct Record<PairDuration> {
  using T = PairDuration;
  static constexpr auto fields = std::tuple{
      Field{"order", &T::order}, Field{"baseline_ns", &T::baseline_ns},
      Field{"candidate_ns", &T::candidate_ns}};
};
template <>
struct Record<PairDurations> {
  using T = PairDurations;
  static constexpr auto fields =
      std::tuple{Field{"p0", &T::p0}, Field{"p1", &T::p1}, Field{"p2", &T::p2},
                 Field{"p3", &T::p3}, Field{"p4", &T::p4}, Field{"p5", &T::p5},
                 Field{"p6", &T::p6}, Field{"p7", &T::p7}};
};
template <>
struct Record<TimingEvidence> {
  using T = TimingEvidence;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"qualification_id", &T::qualification_id},
                 Field{"summary_sha256", &T::summary_sha256},
                 Field{"status", &T::status},
                 Field{"unit", &T::unit},
                 Field{"deadline_seconds", &T::deadline_seconds},
                 Field{"pairs", &T::pairs}};
};
template <>
struct Record<profile::Stack> {
  using T = profile::Stack;
  static constexpr auto fields = std::tuple{
      Field{"python", &T::python}, Field{"trl", &T::trl},
      Field{"torch", &T::torch},   Field{"transformers", &T::transformers},
      Field{"peft", &T::peft},     Field{"accelerate", &T::accelerate},
      Field{"vllm", &T::vllm},     Field{"runtime", &T::runtime}};
};
template <>
struct Record<profile::Device> {
  using T = profile::Device;
  static constexpr auto fields =
      std::tuple{Field{"kind", &T::kind}, Field{"cuda_model", &T::cuda_model},
                 Field{"visible_devices", &T::visible_devices},
                 Field{"physical_identity", &T::physical_identity}};
};
template <>
struct Enum<ContractSchema> {
  static constexpr std::array values{ContractSchema::V2};
};
template <>
struct Enum<SummarySchema> {
  static constexpr std::array values{SummarySchema::V1};
};
template <>
struct Enum<Bundle> {
  static constexpr std::array values{Bundle::ControlsOnly,
                                     Bundle::RescoreFusion, Bundle::RowPacking,
                                     Bundle::Composed};
};
template <>
struct Enum<Method> {
  static constexpr std::array values{Method::DeterministicReplay,
                                     Method::NativeFloor, Method::Bitwise};
};
template <>
struct Enum<FactoryReexecution> {
  static constexpr std::array values{FactoryReexecution::Acknowledged};
};
template <>
struct Enum<Exposure> {
  static constexpr std::array values{Exposure::PrivateEngineeringReport};
};
template <>
struct Enum<ImplementationValidation> {
  static constexpr std::array values{ImplementationValidation::CpuTestedOnly};
};
template <>
struct Enum<CandidatePathValidation> {
  static constexpr std::array values{
      CandidatePathValidation::NotExercised,
      CandidatePathValidation::UnvalidatedCudaVllm};
};
template <>
struct Enum<Evidence> {
  static constexpr std::array values{Evidence::FixedWorkReplayObserved};
};
template <>
struct Enum<Integrity> {
  static constexpr std::array values{Integrity::RecordLevelNotTensorRecomputed};
};
template <>
struct Enum<Region> {
  static constexpr std::array values{Region::LocalFixedWorkUpdateRegion};
};
template <>
struct Enum<Generation> {
  static constexpr std::array values{Generation::RecordedTokensNotReexecuted};
};
template <>
struct Enum<Rewards> {
  static constexpr std::array values{
      Rewards::AdvantagesRecordedRewardsNotReexecuted};
};
template <>
struct Enum<RolloutHook> {
  static constexpr std::array values{RolloutHook::NotExercisedByReplay};
};
template <>
struct Enum<NotEvaluated> {
  static constexpr std::array values{NotEvaluated::NotEvaluated};
};
template <>
struct Enum<WeightSync> {
  static constexpr std::array values{
      WeightSync::PeftMergeUnmergeMirrorOnlyNoEngineSync,
      WeightSync::PeftOutOfPlaceMirrorOnlyNoEngineSync};
};
template <>
struct Enum<Verdict> {
  static constexpr std::array values{Verdict::NotApplicable,
                                     Verdict::InvalidControls,
                                     Verdict::ControlsValid,
                                     Verdict::InsufficientCoverage,
                                     Verdict::CandidateNondeterministic,
                                     Verdict::UnmeasuredStateDrift,
                                     Verdict::OutOfDeclaredBound,
                                     Verdict::BitwiseEqual,
                                     Verdict::WithinDeclaredBound};
};
template <>
struct Enum<Reason> {
  static constexpr std::array values{Reason::None,
                                     Reason::NoEngineMismatchCorrection,
                                     Reason::CandidateGuardNotApplicable,
                                     Reason::ReferenceFidelity,
                                     Reason::VacuousUpdate,
                                     Reason::RepeatNotBitwise,
                                     Reason::PermutationMovedNoRows,
                                     Reason::ControlStatisticUndefined,
                                     Reason::ControlScalarMismatch,
                                     Reason::UnexpectedFrozenChange,
                                     Reason::BoundAdmitsNoUpdate,
                                     Reason::TimedBaselineNonfinite,
                                     Reason::FusionNotExercised,
                                     Reason::MicrostepCoverage,
                                     Reason::PackingNotExercised,
                                     Reason::NoMeasuredPacking,
                                     Reason::ProbeNotExercisedOrFailed,
                                     Reason::OrdinaryWindowUnsupported,
                                     Reason::ComposedNotExercised,
                                     Reason::RowCoverage,
                                     Reason::CandidateNondeterministic,
                                     Reason::UnmeasuredStateDrift,
                                     Reason::CandidateNonfinite,
                                     Reason::CandidateScalarMismatch,
                                     Reason::TimedCandidateNonfinite,
                                     Reason::NotBitwise,
                                     Reason::ExceedsDeclaredBound};
};
template <>
struct Enum<ApplicabilityStatus> {
  static constexpr std::array values{ApplicabilityStatus::Applicable,
                                     ApplicabilityStatus::NotApplicable};
};
template <>
struct Enum<Coverage> {
  static constexpr std::array values{Coverage::Observed,
                                     Coverage::InsufficientCoverage};
};
template <>
struct Enum<FiniteBackward> {
  static constexpr std::array values{FiniteBackward::SampledByProbeNotProved,
                                     FiniteBackward::NotApplicable};
};
template <>
struct Enum<TimingStatus> {
  static constexpr std::array values{
      TimingStatus::NotRequested, TimingStatus::Measured,
      TimingStatus::NotReportedVerdictNotPositive, TimingStatus::OutOfRange};
};
template <>
struct Enum<Statistic> {
  static constexpr std::array values{
      Statistic::EmpiricalPairedNotConfidenceInterval};
};
template <>
struct Enum<TimingRegion> {
  static constexpr std::array values{TimingRegion::PreludeMirrorUpdates};
};
template <>
struct Enum<Fence> {
  static constexpr std::array values{Fence::CudaWindowBoundaries,
                                     Fence::NoneCpu};
};
template <>
struct Enum<ProfileCombination> {
  static constexpr std::array values{ProfileCombination::NotCombined};
};
template <>
struct Enum<DeviceOccupancy> {
  static constexpr std::array values{DeviceOccupancy::NotGpuTime};
};
template <>
struct Enum<RawPrivateReplay> {
  static constexpr std::array values{RawPrivateReplay::PurgedAtRunEnd,
                                     RawPrivateReplay::RetainedByContract};
};
template <>
struct Enum<TimingSchema> {
  static constexpr std::array values{TimingSchema::V1};
};
template <>
struct Enum<DurationUnit> {
  static constexpr std::array values{DurationUnit::HostMonotonicNs};
};
template <>
struct Enum<PairOrder> {
  static constexpr std::array values{PairOrder::BaselineFirst,
                                     PairOrder::CandidateFirst};
};
template <>
struct Enum<profile::Source> {
  static constexpr std::array values{profile::Source::RuntimeObservation};
};
template <>
struct Enum<profile::Attestation> {
  static constexpr std::array values{profile::Attestation::SelfReported};
};
template <>
struct Enum<profile::Framework> {
  static constexpr std::array values{profile::Framework::TrlGrpo};
};
template <>
struct Enum<profile::Python> {
  static constexpr std::array values{profile::Python::V312};
};
template <>
struct Enum<profile::Trl> {
  static constexpr std::array values{profile::Trl::Def29c3};
};
template <>
struct Enum<profile::Torch> {
  static constexpr std::array values{profile::Torch::V2110};
};
template <>
struct Enum<profile::Transformers> {
  static constexpr std::array values{profile::Transformers::V4562};
};
template <>
struct Enum<profile::PeftVersion> {
  static constexpr std::array values{profile::PeftVersion::V0171};
};
template <>
struct Enum<profile::Accelerate> {
  static constexpr std::array values{profile::Accelerate::V1110};
};
template <>
struct Enum<profile::VllmVersion> {
  static constexpr std::array values{profile::VllmVersion::V0230,
                                     profile::VllmVersion::Absent};
};
template <>
struct Enum<profile::Runtime> {
  static constexpr std::array values{
      profile::Runtime::V030, profile::Runtime::V040, profile::Runtime::V050,
      profile::Runtime::V060, profile::Runtime::V070, profile::Runtime::V080};
};
template <>
struct Enum<profile::DeviceKind> {
  static constexpr std::array values{profile::DeviceKind::Cpu,
                                     profile::DeviceKind::Cuda};
};
template <>
struct Enum<profile::CudaModel> {
  static constexpr std::array values{
      profile::CudaModel::A100Sxm440gb, profile::CudaModel::A100Sxm480gb,
      profile::CudaModel::H100Sxm580gb, profile::CudaModel::L4,
      profile::CudaModel::Other,        profile::CudaModel::NotApplicable};
};
template <>
struct Enum<profile::PhysicalIdentity> {
  static constexpr std::array values{profile::PhysicalIdentity::NotObserved};
};
template <>
struct Enum<profile::CleanupScope> {
  static constexpr std::array values{profile::CleanupScope::ProcessGroupOnly};
};
template <>
struct Enum<profile::ForwardedSignal> {
  static constexpr std::array values{
      profile::ForwardedSignal::None, profile::ForwardedSignal::Int,
      profile::ForwardedSignal::Term, profile::ForwardedSignal::Quit};
};
template <>
struct Enum<profile::Clock> {
  static constexpr std::array values{profile::Clock::HostMonotonic};
};
template <>
struct Enum<profile::GpuTime> {
  static constexpr std::array values{profile::GpuTime::NotMeasured};
};
}  // namespace akavion::protocol::qualification::detail
