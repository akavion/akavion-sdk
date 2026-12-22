// Closed field order and enum declaration order from R telemetry.rs.
#pragma once
#include <array>
#include <tuple>

#include "akavion/protocol/telemetry.h"
namespace akavion::protocol::telemetry::detail {
template <typename T, typename M>
struct Field {
  std::string_view key;
  M T::* member;
};
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Enum<EventSchema> {
  static constexpr std::array values{EventSchema::V1};
};
template <>
struct Enum<BatchSchema> {
  static constexpr std::array values{BatchSchema::V1};
};
template <>
struct Enum<OutboxHealthSchema> {
  static constexpr std::array values{OutboxHealthSchema::V1};
};
template <>
struct Enum<OutboxWriter> {
  static constexpr std::array values{OutboxWriter::Open, OutboxWriter::Closed};
};
template <>
struct Enum<ConsentVersion> {
  static constexpr std::array values{ConsentVersion::V1};
};
template <>
struct Enum<ConsentCategory> {
  static constexpr std::array values{
      ConsentCategory::Planning, ConsentCategory::Lifecycle,
      ConsentCategory::Progress, ConsentCategory::Metrics,
      ConsentCategory::Evals,    ConsentCategory::Accounting};
};
template <>
struct Enum<Kind> {
  static constexpr std::array values{
      Kind::RunStarted,      Kind::EmitterStarted, Kind::Heartbeat,
      Kind::Progress,        Kind::Metrics,        Kind::Eval,
      Kind::Failure,         Kind::GpuVisibility,  Kind::GpuBinding,
      Kind::ProcessInterval, Kind::RunEnded,       Kind::OutboxDrops};
};
template <>
struct Enum<Mode> {
  static constexpr std::array values{Mode::Profile,          Mode::Optimize,
                                     Mode::BaselineFallback, Mode::TrialQualify,
                                     Mode::TrialLive,        Mode::Generic};
};
template <>
struct Enum<ObservedFramework> {
  static constexpr std::array values{
      ObservedFramework::TrlGrpo,   ObservedFramework::VerlPpo,
      ObservedFramework::Unknown,   ObservedFramework::SkyrlGrpo,
      ObservedFramework::MilesGrpo, ObservedFramework::SlimeGrpo};
};
template <>
struct Enum<SdkVersion> {
  static constexpr std::array values{SdkVersion::V070, SdkVersion::V080};
};
template <>
struct Enum<ExecutedStrategy> {
  static constexpr std::array values{ExecutedStrategy::Baseline,
                                     ExecutedStrategy::RescoreFusion,
                                     ExecutedStrategy::ComposedExact};
};
template <>
struct Enum<Role> {
  static constexpr std::array values{Role::Coordinator, Role::Rank,
                                     Role::Worker};
};
template <>
struct Enum<WorkerKind> {
  static constexpr std::array values{WorkerKind::Trainer,   WorkerKind::Rollout,
                                     WorkerKind::Reference, WorkerKind::Critic,
                                     WorkerKind::Reward,    WorkerKind::Other};
};
template <>
struct Enum<Phase> {
  static constexpr std::array values{
      Phase::Setup,      Phase::Generation, Phase::Scoring,    Phase::Reference,
      Phase::Reward,     Phase::Update,     Phase::WeightSync, Phase::Eval,
      Phase::Checkpoint, Phase::Idle,       Phase::Teardown};
};
template <>
struct Enum<TimingBasis> {
  static constexpr std::array values{TimingBasis::HostMonotonicAsync,
                                     TimingBasis::HostSynchronizedDiagnostic};
};
template <>
struct Enum<FailureCode> {
  static constexpr std::array values{FailureCode::GuardRefusal,
                                     FailureCode::GuardDrift,
                                     FailureCode::Oom,
                                     FailureCode::ExceptionPython,
                                     FailureCode::ExceptionNative,
                                     FailureCode::Signal,
                                     FailureCode::Deadline,
                                     FailureCode::OutboxFull,
                                     FailureCode::Unknown};
};
template <>
struct Enum<NativeReason> {
  static constexpr std::array values{
      NativeReason::ActivationCostBoundExceeded,
      NativeReason::BackendException,
      NativeReason::Evaluation,
      NativeReason::FreshHorizonRequired,
      NativeReason::MisalignedGeneration,
      NativeReason::MultiProcess,
      NativeReason::NativeBuildMismatch,
      NativeReason::NativeFactsInvalid,
      NativeReason::NativePanic,
      NativeReason::NativeRecordFailedUnknownPartial,
      NativeReason::NoEngineMismatchCorrection,
      NativeReason::PartialTraining,
      NativeReason::ProfileBindingMismatch,
      NativeReason::RescoreFusionGuardFailed,
      NativeReason::RuntimeStepDrift,
      NativeReason::StochasticForward,
      NativeReason::TrainingManifest,
      NativeReason::UnknownRatioMode,
      NativeReason::UnrecognizedTrainerSource,
      NativeReason::UnsupportedLossType};
};
template <>
struct Enum<FallbackReason> {
  static constexpr std::array values{FallbackReason::PlanningConsentMissing,
                                     FallbackReason::AuthorizationUnavailable,
                                     FallbackReason::AuthorizationExpired,
                                     FallbackReason::AuthorizationInvalid,
                                     FallbackReason::StrategyNotApproved,
                                     FallbackReason::PlannerUnavailable,
                                     FallbackReason::PlannerTimeout,
                                     FallbackReason::PlannerBusy,
                                     FallbackReason::UnsupportedStack,
                                     FallbackReason::LocalAdmissionFailed,
                                     FallbackReason::StaticFusionRefused,
                                     FallbackReason::StaticComposedRefused,
                                     FallbackReason::ComposedExactGuardFailed};
};
template <>
struct Enum<TerminalStatus> {
  static constexpr std::array values{
      TerminalStatus::Completed, TerminalStatus::Failed,
      TerminalStatus::FailedPartial, TerminalStatus::Refused,
      TerminalStatus::Stopped};
};
template <>
struct Enum<Coverage> {
  static constexpr std::array values{Coverage::TrainerObserved,
                                     Coverage::EntrypointOnly};
};
template <>
struct Enum<AllocationSource> {
  static constexpr std::array values{AllocationSource::OwnerDeclared,
                                     AllocationSource::SchedulerReported};
};
template <>
struct Enum<RateSource> {
  static constexpr std::array values{RateSource::OwnerEntered};
};
template <>
struct Enum<AccountingBasis> {
  static constexpr std::array values{
      AccountingBasis::ObservedProcessLowerBound,
      AccountingBasis::OwnerDeclaredAllocation,
      AccountingBasis::SchedulerReportedAllocation};
};
template <>
struct Enum<Nonfinite> {
  static constexpr std::array values{Nonfinite::Nan, Nonfinite::Infinity,
                                     Nonfinite::NegativeInfinity};
};
template <>
struct Enum<Rejection> {
  static constexpr std::array values{
      Rejection::RunIdMismatch,        Rejection::CoordinatorMismatch,
      Rejection::RegistrationMismatch, Rejection::ConsentRequired,
      Rejection::UndeclaredMetric,     Rejection::UndeclaredEval,
      Rejection::RankOutOfRange,       Rejection::EntrypointOnly,
      Rejection::StrategyMismatch,     Rejection::TimestampRange,
      Rejection::MonotonicOrder,       Rejection::InvalidArtifact};
};
template <>
struct Record<Consent> {
  using T = Consent;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema}, Field{"categories", &T::categories}};
};
template <>
struct Record<RunStarted> {
  using T = RunStarted;
  static constexpr auto fields =
      std::tuple{Field{"mode", &T::mode},
                 Field{"framework", &T::framework},
                 Field{"coverage", &T::coverage},
                 Field{"sdk_version", &T::sdk_version},
                 Field{"adapter_version", &T::adapter_version},
                 Field{"runtime_version", &T::runtime_version},
                 Field{"strategy", &T::strategy},
                 Field{"authorization_id", &T::authorization_id},
                 Field{"fallback_reason", &T::fallback_reason},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"role", &T::role},
                 Field{"world_size", &T::world_size},
                 Field{"heartbeat_interval_s", &T::heartbeat_interval_s},
                 Field{"consent_version", &T::consent_version},
                 Field{"consent_categories", &T::consent_categories},
                 Field{"declared_metric_ids", &T::declared_metric_ids},
                 Field{"declared_eval_ids", &T::declared_eval_ids}};
};
template <>
struct Record<Registration> {
  using T = Registration;
  static constexpr auto fields =
      std::tuple{Field{"emitter_id", &T::emitter_id},
                 Field{"mode", &T::mode},
                 Field{"framework", &T::framework},
                 Field{"coverage", &T::coverage},
                 Field{"sdk_version", &T::sdk_version},
                 Field{"adapter_version", &T::adapter_version},
                 Field{"runtime_version", &T::runtime_version},
                 Field{"strategy", &T::strategy},
                 Field{"authorization_id", &T::authorization_id},
                 Field{"fallback_reason", &T::fallback_reason},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"role", &T::role},
                 Field{"world_size", &T::world_size},
                 Field{"heartbeat_interval_s", &T::heartbeat_interval_s},
                 Field{"consent_version", &T::consent_version},
                 Field{"consent_categories", &T::consent_categories},
                 Field{"declared_metric_ids", &T::declared_metric_ids},
                 Field{"declared_eval_ids", &T::declared_eval_ids}};
};
template <>
struct Record<Metric> {
  using T = Metric;
  static constexpr auto fields =
      std::tuple{Field{"id", &T::id}, Field{"value", &T::value}};
};
template <>
struct Record<EmitterStarted> {
  using T = EmitterStarted;
  static constexpr auto fields =
      std::tuple{Field{"role", &T::role}, Field{"rank", &T::rank},
                 Field{"worker_kind", &T::worker_kind}};
};
template <>
struct Record<Heartbeat> {
  using T = Heartbeat;
  static constexpr auto fields = std::tuple{
      Field{"completed_steps", &T::completed_steps}, Field{"phase", &T::phase}};
};
template <>
struct Record<Metrics> {
  using T = Metrics;
  static constexpr auto fields =
      std::tuple{Field{"step", &T::step}, Field{"values", &T::values}};
};
template <>
struct Record<Eval> {
  using T = Eval;
  static constexpr auto fields =
      std::tuple{Field{"step", &T::step}, Field{"eval_id", &T::eval_id},
                 Field{"values", &T::values}};
};
template <>
struct Record<Failure> {
  using T = Failure;
  static constexpr auto fields =
      std::tuple{Field{"code", &T::code}, Field{"reason", &T::reason},
                 Field{"phase", &T::phase},
                 Field{"last_completed_step", &T::last_completed_step},
                 Field{"update_may_be_partial", &T::update_may_be_partial}};
};
template <>
struct Record<VisibleGpuGroup> {
  using T = VisibleGpuGroup;
  static constexpr auto fields =
      std::tuple{Field{"model", &T::model}, Field{"count", &T::count}};
};
template <>
struct Record<GpuVisibility> {
  using T = GpuVisibility;
  static constexpr auto fields = std::tuple{Field{"models", &T::models}};
};
template <>
struct Record<BoundGpu> {
  using T = BoundGpu;
  static constexpr auto fields =
      std::tuple{Field{"gpu_key", &T::gpu_key}, Field{"model", &T::model},
                 Field{"memory_gib", &T::memory_gib}};
};
template <>
struct Record<GpuBinding> {
  using T = GpuBinding;
  static constexpr auto fields = std::tuple{Field{"gpus", &T::gpus}};
};
template <>
struct Record<ProcessInterval> {
  using T = ProcessInterval;
  static constexpr auto fields =
      std::tuple{Field{"start_utc_ns", &T::start_utc_ns},
                 Field{"end_utc_ns", &T::end_utc_ns},
                 Field{"start_mono_ns", &T::start_mono_ns},
                 Field{"end_mono_ns", &T::end_mono_ns}};
};
template <>
struct Record<RunEnded> {
  using T = RunEnded;
  static constexpr auto fields =
      std::tuple{Field{"status", &T::status},
                 Field{"completed_steps", &T::completed_steps},
                 Field{"executed_strategy", &T::executed_strategy},
                 Field{"fallback_reason", &T::fallback_reason},
                 Field{"record_sha256", &T::record_sha256}};
};
template <>
struct Record<Progress> {
  using T = Progress;
  static constexpr auto fields =
      std::tuple{Field{"from_step", &T::from_step},
                 Field{"to_step", &T::to_step},
                 Field{"completed_steps", &T::completed_steps},
                 Field{"samples", &T::samples},
                 Field{"tokens", &T::tokens},
                 Field{"phase_ns", &T::phase_ns},
                 Field{"timing_basis", &T::timing_basis}};
};
template <>
struct Record<OutboxDrops> {
  using T = OutboxDrops;
  static constexpr auto fields = std::tuple{Field{"counts", &T::counts}};
};
template <>
struct Record<OutboxHealth> {
  using T = OutboxHealth;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"emitter_id", &T::emitter_id},
                 Field{"published_through_seq", &T::published_through_seq},
                 Field{"writer", &T::writer},
                 Field{"dropped", &T::dropped},
                 Field{"append_failed", &T::append_failed},
                 Field{"durability_uncertain", &T::durability_uncertain},
                 Field{"health_write_failures", &T::health_write_failures}};
};
template <>
struct Record<TaggedMetric> {
  using T = TaggedMetric;
  static constexpr auto fields = std::tuple{Field{"nonfinite", &T::nonfinite}};
};
template <>
struct Record<StrategyRef> {
  using T = StrategyRef;
  static constexpr auto fields = std::tuple{
      Field{"strategy_id", &T::strategy_id}, Field{"version", &T::version}};
};
template <>
struct Enum<Runtime> {
  static constexpr std::array values{Runtime::V030, Runtime::V040,
                                     Runtime::V050, Runtime::V060,
                                     Runtime::V070, Runtime::V080};
};
template <>
struct Enum<CudaModel> {
  static constexpr std::array values{
      CudaModel::A100Sxm440gb, CudaModel::A100Sxm480gb,
      CudaModel::H100Sxm580gb, CudaModel::L4,
      CudaModel::Other,        CudaModel::NotApplicable};
};
}  // namespace akavion::protocol::telemetry::detail
