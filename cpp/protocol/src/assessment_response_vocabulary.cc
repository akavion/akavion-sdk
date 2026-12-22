#include "akavion/protocol/assessment_response.h"
namespace akavion::protocol::assessment {
std::string_view label(BaselineReason v) noexcept {
  switch (v) {
    case BaselineReason::InputRefused:
      return "input_refused";
    case BaselineReason::NoCandidatePermitted:
      return "no_candidate_permitted";
    case BaselineReason::NoEligibleCandidate:
      return "no_eligible_candidate";
    case BaselineReason::BreakEvenEvidenceUnavailable:
      return "break_even_evidence_unavailable";
  }
  return {};
}
std::string_view label(BindingMismatch v) noexcept {
  switch (v) {
    case BindingMismatch::ProfileId:
      return "profile_id";
    case BindingMismatch::Stack:
      return "stack";
    case BindingMismatch::Device:
      return "device";
    case BindingMismatch::WeightSync:
      return "weight_sync";
  }
  return {};
}
std::string_view label(ProfileContradiction v) noexcept {
  switch (v) {
    case ProfileContradiction::Iterations:
      return "iterations";
    case ProfileContradiction::GenerationGeometry:
      return "generation_geometry";
    case ProfileContradiction::Loss:
      return "loss";
    case ProfileContradiction::Beta:
      return "beta";
    case ProfileContradiction::EntropyBonus:
      return "entropy_bonus";
    case ProfileContradiction::Precision:
      return "precision";
    case ProfileContradiction::Architecture:
      return "architecture";
    case ProfileContradiction::ModelClass:
      return "model_class";
    case ProfileContradiction::Family:
      return "family";
    case ProfileContradiction::CustomForward:
      return "custom_forward";
    case ProfileContradiction::LossKernel:
      return "loss_kernel";
    case ProfileContradiction::EngineCorrection:
      return "engine_correction";
    case ProfileContradiction::UnrecognizedTrainerSource:
      return "unrecognized_trainer_source";
    case ProfileContradiction::StochasticForward:
      return "stochastic_forward";
    case ProfileContradiction::NoEngineMismatchCorrection:
      return "no_engine_mismatch_correction";
    case ProfileContradiction::MisalignedGeneration:
      return "misaligned_generation";
    case ProfileContradiction::UnsupportedLossType:
      return "unsupported_loss_type";
    case ProfileContradiction::UnknownRatioMode:
      return "unknown_ratio_mode";
    case ProfileContradiction::MultiProcess:
      return "multi_process";
    case ProfileContradiction::PackingLoss:
      return "packing_loss";
    case ProfileContradiction::PackingCorrectionLevel:
      return "packing_correction_level";
    case ProfileContradiction::PackingAccumulation:
      return "packing_accumulation";
    case ProfileContradiction::PackingDevices:
      return "packing_devices";
  }
  return {};
}
std::string_view label(NumericalMismatch v) noexcept {
  switch (v) {
    case NumericalMismatch::Method:
      return "method";
    case NumericalMismatch::Floor:
      return "floor";
    case NumericalMismatch::Allowance:
      return "allowance";
  }
  return {};
}
std::string_view label(RuleClassification v) noexcept {
  switch (v) {
    case RuleClassification::DeclaredExactOverRealsNotCertified:
      return "declared_exact_over_reals_not_certified";
    case RuleClassification::ExperimentalGuardedUnproved:
      return "experimental_guarded_unproved";
  }
  return {};
}
std::string_view label(NotEvaluated v) noexcept {
  switch (v) {
    case NotEvaluated::NotEvaluated:
      return "not_evaluated";
  }
  return {};
}
std::string_view label(TimeToScore v) noexcept {
  switch (v) {
    case TimeToScore::UnsupportedNoOutcomeEvidence:
      return "unsupported_no_outcome_evidence";
  }
  return {};
}
std::string_view label(CostCompleteness v) noexcept {
  switch (v) {
    case CostCompleteness::VisibleReportsOnlyIncomplete:
      return "visible_reports_only_incomplete";
  }
  return {};
}
std::string_view label(ProgressScope v) noexcept {
  switch (v) {
    case ProgressScope::DiscardedNotTrainingProgress:
      return "discarded_not_training_progress";
  }
  return {};
}
std::string_view label(UnavailableTiming v) noexcept {
  switch (v) {
    case UnavailableTiming::NotRequested:
      return "not_requested";
    case UnavailableTiming::OutOfRange:
      return "out_of_range";
  }
  return {};
}
std::string_view label(ResponseSchema v) noexcept {
  switch (v) {
    case ResponseSchema::V1:
      return "akavion.assessment-response.v1";
    case ResponseSchema::V2:
      return "akavion.assessment-response.v2";
  }
  return {};
}
std::string_view label(Evidence v) noexcept {
  switch (v) {
    case Evidence::SelfReportedInputsAssessedNotExecuted:
      return "self_reported_inputs_assessed_not_executed";
  }
  return {};
}
std::string_view label(Authority v) noexcept {
  switch (v) {
    case Authority::NoneNonRunnable:
      return "none_non_runnable";
  }
  return {};
}
std::string_view label(AlgorithmIr v) noexcept {
  switch (v) {
    case AlgorithmIr::NotImported:
      return "not_imported";
  }
  return {};
}
std::string_view label(Relaxations v) noexcept {
  switch (v) {
    case Relaxations::NotSupported:
      return "not_supported";
  }
  return {};
}
std::string_view label(Comparison v) noexcept {
  switch (v) {
    case Comparison::NotComparable:
      return "not_comparable";
  }
  return {};
}
std::string_view label(Implementation v) noexcept {
  switch (v) {
    case Implementation::CpuTestedOnly:
      return "cpu_tested_only";
  }
  return {};
}
std::string_view label(ProductPath v) noexcept {
  switch (v) {
    case ProductPath::UnvalidatedCudaVllm:
      return "unvalidated_cuda_vllm";
  }
  return {};
}
std::string_view label(Attestation v) noexcept {
  switch (v) {
    case Attestation::SelfReported:
      return "self_reported";
  }
  return {};
}
std::string_view label(GpuTime v) noexcept {
  switch (v) {
    case GpuTime::NotMeasured:
      return "not_measured";
  }
  return {};
}
std::string_view label(DeviceOccupancy v) noexcept {
  switch (v) {
    case DeviceOccupancy::NotGpuTime:
      return "not_gpu_time";
  }
  return {};
}
std::string_view label(InputRefusal v) noexcept {
  switch (v) {
    case InputRefusal::InvalidPolicy:
      return "invalid_policy";
    case InputRefusal::InvalidProfile:
      return "invalid_profile";
    case InputRefusal::ProfileRuntimeUnsupported:
      return "profile_runtime_unsupported";
    case InputRefusal::InvalidNow:
      return "invalid_now";
    case InputRefusal::ProfileFromFuture:
      return "profile_from_future";
    case InputRefusal::ProfileStale:
      return "profile_stale";
    case InputRefusal::TooManyReports:
      return "too_many_reports";
    case InputRefusal::InvalidReport:
      return "invalid_report";
    case InputRefusal::ControlsOnlyReport:
      return "controls_only_report";
    case InputRefusal::QualificationIdReuse:
      return "qualification_id_reuse";
    case InputRefusal::TooManyTimings:
      return "too_many_timings";
    case InputRefusal::UnboundTiming:
      return "unbound_timing";
    case InputRefusal::DuplicateTiming:
      return "duplicate_timing";
  }
  return {};
}
std::string_view label(SessionRefusal v) noexcept {
  switch (v) {
    case SessionRefusal::TooManyExports:
      return "too_many_exports";
    case SessionRefusal::InvalidExport:
      return "invalid_export";
    case SessionRefusal::SessionIdConflict:
      return "session_id_conflict";
  }
  return {};
}
std::string_view label(SessionAttestation v) noexcept {
  switch (v) {
    case SessionAttestation::SelfReportedUnauthenticated:
      return "self_reported_unauthenticated";
  }
  return {};
}
std::string_view label(SessionIdentity v) noexcept {
  switch (v) {
    case SessionIdentity::DeclaredNonceNotDistinctWork:
      return "declared_nonce_not_distinct_work";
  }
  return {};
}
std::string_view label(Deduplication v) noexcept {
  switch (v) {
    case Deduplication::ExactBytesWithinOneCallOnly:
      return "exact_bytes_within_one_call_only";
  }
  return {};
}
std::string_view label(SessionBinding v) noexcept {
  switch (v) {
    case SessionBinding::UnboundNoWorkloadProfileHardwareOrTime:
      return "unbound_no_workload_profile_hardware_or_time";
  }
  return {};
}
std::string_view label(HostWall v) noexcept {
  switch (v) {
    case HostWall::CumulativeLowerBoundMeasuredTerminalsOnly:
      return "cumulative_lower_bound_measured_terminals_only";
  }
  return {};
}
std::string_view label(SessionCompleteness v) noexcept {
  switch (v) {
    case SessionCompleteness::ExcludedAndUnknownCostsUnbounded:
      return "excluded_and_unknown_costs_unbounded";
  }
  return {};
}
std::string_view label(NotRecorded v) noexcept {
  switch (v) {
    case NotRecorded::NotRecorded:
      return "not_recorded";
  }
  return {};
}
}  // namespace akavion::protocol::assessment
