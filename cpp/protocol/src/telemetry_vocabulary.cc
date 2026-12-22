#include "telemetry_metadata.h"
namespace akavion::protocol::telemetry {
std::string_view label(EventSchema value) noexcept {
  switch (value) {
    case EventSchema::V1:
      return "akavion.run-event.v1";
  }
  return {};
}
std::string_view label(BatchSchema value) noexcept {
  switch (value) {
    case BatchSchema::V1:
      return "akavion.run-event-batch.v1";
  }
  return {};
}
std::string_view label(OutboxHealthSchema value) noexcept {
  switch (value) {
    case OutboxHealthSchema::V1:
      return "akavion.outbox-health.v1";
  }
  return {};
}
std::string_view label(OutboxWriter value) noexcept {
  switch (value) {
    case OutboxWriter::Open:
      return "open";
    case OutboxWriter::Closed:
      return "closed";
  }
  return {};
}
std::string_view label(ConsentVersion value) noexcept {
  switch (value) {
    case ConsentVersion::V1:
      return "akavion.telemetry-consent.v1";
  }
  return {};
}
std::string_view label(ConsentCategory value) noexcept {
  switch (value) {
    case ConsentCategory::Planning:
      return "planning";
    case ConsentCategory::Lifecycle:
      return "lifecycle";
    case ConsentCategory::Progress:
      return "progress";
    case ConsentCategory::Metrics:
      return "metrics";
    case ConsentCategory::Evals:
      return "evals";
    case ConsentCategory::Accounting:
      return "accounting";
  }
  return {};
}
std::string_view label(Kind value) noexcept {
  switch (value) {
    case Kind::RunStarted:
      return "run_started";
    case Kind::EmitterStarted:
      return "emitter_started";
    case Kind::Heartbeat:
      return "heartbeat";
    case Kind::Progress:
      return "progress";
    case Kind::Metrics:
      return "metrics";
    case Kind::Eval:
      return "eval";
    case Kind::Failure:
      return "failure";
    case Kind::GpuVisibility:
      return "gpu_visibility";
    case Kind::GpuBinding:
      return "gpu_binding";
    case Kind::ProcessInterval:
      return "process_interval";
    case Kind::RunEnded:
      return "run_ended";
    case Kind::OutboxDrops:
      return "outbox_drops";
  }
  return {};
}
std::string_view label(Mode value) noexcept {
  switch (value) {
    case Mode::Profile:
      return "profile";
    case Mode::Optimize:
      return "optimize";
    case Mode::BaselineFallback:
      return "baseline_fallback";
    case Mode::TrialQualify:
      return "trial_qualify";
    case Mode::TrialLive:
      return "trial_live";
    case Mode::Generic:
      return "generic";
  }
  return {};
}
std::string_view label(ObservedFramework value) noexcept {
  switch (value) {
    case ObservedFramework::TrlGrpo:
      return "trl_grpo";
    case ObservedFramework::VerlPpo:
      return "verl_ppo";
    case ObservedFramework::SkyrlGrpo:
      return "skyrl_grpo";
    case ObservedFramework::MilesGrpo:
      return "miles_grpo";
    case ObservedFramework::SlimeGrpo:
      return "slime_grpo";
    case ObservedFramework::Unknown:
      return "unknown";
  }
  return {};
}
std::string_view label(SdkVersion value) noexcept {
  switch (value) {
    case SdkVersion::V070:
      return "0.7.0";
    case SdkVersion::V080:
      return "0.8.0";
  }
  return {};
}
std::string_view label(ExecutedStrategy value) noexcept {
  switch (value) {
    case ExecutedStrategy::Baseline:
      return "baseline";
    case ExecutedStrategy::RescoreFusion:
      return "rescore_fusion";
    case ExecutedStrategy::ComposedExact:
      return "composed_exact";
  }
  return {};
}
std::string_view label(Role value) noexcept {
  switch (value) {
    case Role::Coordinator:
      return "coordinator";
    case Role::Rank:
      return "rank";
    case Role::Worker:
      return "worker";
  }
  return {};
}
std::string_view label(WorkerKind value) noexcept {
  switch (value) {
    case WorkerKind::Trainer:
      return "trainer";
    case WorkerKind::Rollout:
      return "rollout";
    case WorkerKind::Reference:
      return "reference";
    case WorkerKind::Critic:
      return "critic";
    case WorkerKind::Reward:
      return "reward";
    case WorkerKind::Other:
      return "other";
  }
  return {};
}
std::string_view label(Phase value) noexcept {
  switch (value) {
    case Phase::Setup:
      return "setup";
    case Phase::Generation:
      return "generation";
    case Phase::Scoring:
      return "scoring";
    case Phase::Reference:
      return "reference";
    case Phase::Reward:
      return "reward";
    case Phase::Update:
      return "update";
    case Phase::WeightSync:
      return "weight_sync";
    case Phase::Eval:
      return "eval";
    case Phase::Checkpoint:
      return "checkpoint";
    case Phase::Idle:
      return "idle";
    case Phase::Teardown:
      return "teardown";
  }
  return {};
}
std::string_view label(TimingBasis value) noexcept {
  switch (value) {
    case TimingBasis::HostMonotonicAsync:
      return "host_monotonic_async";
    case TimingBasis::HostSynchronizedDiagnostic:
      return "host_synchronized_diagnostic";
  }
  return {};
}
std::string_view label(FailureCode value) noexcept {
  switch (value) {
    case FailureCode::GuardRefusal:
      return "guard_refusal";
    case FailureCode::GuardDrift:
      return "guard_drift";
    case FailureCode::Oom:
      return "oom";
    case FailureCode::ExceptionPython:
      return "exception_python";
    case FailureCode::ExceptionNative:
      return "exception_native";
    case FailureCode::Signal:
      return "signal";
    case FailureCode::Deadline:
      return "deadline";
    case FailureCode::OutboxFull:
      return "outbox_full";
    case FailureCode::Unknown:
      return "unknown";
  }
  return {};
}
std::string_view label(NativeReason value) noexcept {
  switch (value) {
    case NativeReason::ActivationCostBoundExceeded:
      return "activation_cost_bound_exceeded";
    case NativeReason::BackendException:
      return "backend_exception";
    case NativeReason::Evaluation:
      return "evaluation";
    case NativeReason::FreshHorizonRequired:
      return "fresh_horizon_required";
    case NativeReason::MisalignedGeneration:
      return "misaligned_generation";
    case NativeReason::MultiProcess:
      return "multi_process";
    case NativeReason::NativeBuildMismatch:
      return "native_build_mismatch";
    case NativeReason::NativeFactsInvalid:
      return "native_facts_invalid";
    case NativeReason::NativePanic:
      return "native_panic";
    case NativeReason::NativeRecordFailedUnknownPartial:
      return "native_record_failed_unknown_partial";
    case NativeReason::NoEngineMismatchCorrection:
      return "no_engine_mismatch_correction";
    case NativeReason::PartialTraining:
      return "partial_training";
    case NativeReason::ProfileBindingMismatch:
      return "profile_binding_mismatch";
    case NativeReason::RescoreFusionGuardFailed:
      return "rescore_fusion_guard_failed";
    case NativeReason::RuntimeStepDrift:
      return "runtime_step_drift";
    case NativeReason::StochasticForward:
      return "stochastic_forward";
    case NativeReason::TrainingManifest:
      return "training_manifest";
    case NativeReason::UnknownRatioMode:
      return "unknown_ratio_mode";
    case NativeReason::UnrecognizedTrainerSource:
      return "unrecognized_trainer_source";
    case NativeReason::UnsupportedLossType:
      return "unsupported_loss_type";
  }
  return {};
}
std::string_view label(FallbackReason value) noexcept {
  switch (value) {
    case FallbackReason::PlanningConsentMissing:
      return "planning_consent_missing";
    case FallbackReason::AuthorizationUnavailable:
      return "authorization_unavailable";
    case FallbackReason::AuthorizationExpired:
      return "authorization_expired";
    case FallbackReason::AuthorizationInvalid:
      return "authorization_invalid";
    case FallbackReason::StrategyNotApproved:
      return "strategy_not_approved";
    case FallbackReason::PlannerUnavailable:
      return "planner_unavailable";
    case FallbackReason::PlannerTimeout:
      return "planner_timeout";
    case FallbackReason::PlannerBusy:
      return "planner_busy";
    case FallbackReason::UnsupportedStack:
      return "unsupported_stack";
    case FallbackReason::LocalAdmissionFailed:
      return "local_admission_failed";
    case FallbackReason::StaticFusionRefused:
      return "static_fusion_refused";
    case FallbackReason::StaticComposedRefused:
      return "static_composed_refused";
    case FallbackReason::ComposedExactGuardFailed:
      return "composed_exact_guard_failed";
  }
  return {};
}
std::string_view label(TerminalStatus value) noexcept {
  switch (value) {
    case TerminalStatus::Completed:
      return "completed";
    case TerminalStatus::Failed:
      return "failed";
    case TerminalStatus::FailedPartial:
      return "failed_partial";
    case TerminalStatus::Refused:
      return "refused";
    case TerminalStatus::Stopped:
      return "stopped";
  }
  return {};
}
std::string_view label(Coverage value) noexcept {
  switch (value) {
    case Coverage::TrainerObserved:
      return "trainer_observed";
    case Coverage::EntrypointOnly:
      return "entrypoint_only";
  }
  return {};
}
std::string_view label(AllocationSource value) noexcept {
  switch (value) {
    case AllocationSource::OwnerDeclared:
      return "owner_declared";
    case AllocationSource::SchedulerReported:
      return "scheduler_reported";
  }
  return {};
}
std::string_view label(RateSource value) noexcept {
  switch (value) {
    case RateSource::OwnerEntered:
      return "owner_entered";
  }
  return {};
}
std::string_view label(AccountingBasis value) noexcept {
  switch (value) {
    case AccountingBasis::ObservedProcessLowerBound:
      return "observed_process_lower_bound";
    case AccountingBasis::OwnerDeclaredAllocation:
      return "owner_declared_allocation";
    case AccountingBasis::SchedulerReportedAllocation:
      return "scheduler_reported_allocation";
  }
  return {};
}
std::string_view label(Nonfinite value) noexcept {
  switch (value) {
    case Nonfinite::Nan:
      return "nan";
    case Nonfinite::Infinity:
      return "inf";
    case Nonfinite::NegativeInfinity:
      return "-inf";
  }
  return {};
}
std::string_view label(Rejection value) noexcept {
  switch (value) {
    case Rejection::RunIdMismatch:
      return "run_id_mismatch";
    case Rejection::CoordinatorMismatch:
      return "coordinator_mismatch";
    case Rejection::RegistrationMismatch:
      return "registration_mismatch";
    case Rejection::ConsentRequired:
      return "consent_required";
    case Rejection::UndeclaredMetric:
      return "undeclared_metric";
    case Rejection::UndeclaredEval:
      return "undeclared_eval";
    case Rejection::RankOutOfRange:
      return "rank_out_of_range";
    case Rejection::EntrypointOnly:
      return "entrypoint_only";
    case Rejection::StrategyMismatch:
      return "strategy_mismatch";
    case Rejection::TimestampRange:
      return "timestamp_range";
    case Rejection::MonotonicOrder:
      return "monotonic_order";
    case Rejection::InvalidArtifact:
      return "invalid_artifact";
  }
  return {};
}
}  // namespace akavion::protocol::telemetry
