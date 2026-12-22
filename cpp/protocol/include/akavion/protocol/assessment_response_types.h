#pragma once
#include <variant>

#include "akavion/protocol/assessment_request.h"
#include "akavion/protocol/calibration.h"
namespace akavion::protocol::assessment {
// Historical closed wire vocabularies and owned untrusted DTO scalars. None of
// these values establishes evidence origin, measured GPU cost or authority.

enum class BaselineReason : std::uint8_t {
  InputRefused,
  NoCandidatePermitted,
  NoEligibleCandidate,
  BreakEvenEvidenceUnavailable
};
[[nodiscard]] std::string_view label(BaselineReason) noexcept;
enum class BindingMismatch : std::uint8_t {
  ProfileId,
  Stack,
  Device,
  WeightSync
};
[[nodiscard]] std::string_view label(BindingMismatch) noexcept;
enum class ProfileContradiction : std::uint8_t {
  Iterations,
  GenerationGeometry,
  Loss,
  Beta,
  EntropyBonus,
  Precision,
  Architecture,
  ModelClass,
  Family,
  CustomForward,
  LossKernel,
  EngineCorrection,
  UnrecognizedTrainerSource,
  StochasticForward,
  NoEngineMismatchCorrection,
  MisalignedGeneration,
  UnsupportedLossType,
  UnknownRatioMode,
  MultiProcess,
  PackingLoss,
  PackingCorrectionLevel,
  PackingAccumulation,
  PackingDevices
};
[[nodiscard]] std::string_view label(ProfileContradiction) noexcept;
enum class NumericalMismatch : std::uint8_t { Method, Floor, Allowance };
[[nodiscard]] std::string_view label(NumericalMismatch) noexcept;
enum class RuleClassification : std::uint8_t {
  DeclaredExactOverRealsNotCertified,
  ExperimentalGuardedUnproved
};
[[nodiscard]] std::string_view label(RuleClassification) noexcept;
enum class NotEvaluated : std::uint8_t { NotEvaluated };
[[nodiscard]] std::string_view label(NotEvaluated) noexcept;
enum class TimeToScore : std::uint8_t { UnsupportedNoOutcomeEvidence };
[[nodiscard]] std::string_view label(TimeToScore) noexcept;
enum class CostCompleteness : std::uint8_t { VisibleReportsOnlyIncomplete };
[[nodiscard]] std::string_view label(CostCompleteness) noexcept;
enum class ProgressScope : std::uint8_t { DiscardedNotTrainingProgress };
[[nodiscard]] std::string_view label(ProgressScope) noexcept;
enum class UnavailableTiming : std::uint8_t { NotRequested, OutOfRange };
[[nodiscard]] std::string_view label(UnavailableTiming) noexcept;
enum class ResponseSchema : std::uint8_t { V1, V2 };
[[nodiscard]] std::string_view label(ResponseSchema) noexcept;
enum class Evidence : std::uint8_t { SelfReportedInputsAssessedNotExecuted };
[[nodiscard]] std::string_view label(Evidence) noexcept;
enum class Authority : std::uint8_t { NoneNonRunnable };
[[nodiscard]] std::string_view label(Authority) noexcept;
enum class AlgorithmIr : std::uint8_t { NotImported };
[[nodiscard]] std::string_view label(AlgorithmIr) noexcept;
enum class Relaxations : std::uint8_t { NotSupported };
[[nodiscard]] std::string_view label(Relaxations) noexcept;
enum class Comparison : std::uint8_t { NotComparable };
[[nodiscard]] std::string_view label(Comparison) noexcept;
enum class Implementation : std::uint8_t { CpuTestedOnly };
[[nodiscard]] std::string_view label(Implementation) noexcept;
enum class ProductPath : std::uint8_t { UnvalidatedCudaVllm };
[[nodiscard]] std::string_view label(ProductPath) noexcept;
enum class Attestation : std::uint8_t { SelfReported };
[[nodiscard]] std::string_view label(Attestation) noexcept;
enum class GpuTime : std::uint8_t { NotMeasured };
[[nodiscard]] std::string_view label(GpuTime) noexcept;
enum class DeviceOccupancy : std::uint8_t { NotGpuTime };
[[nodiscard]] std::string_view label(DeviceOccupancy) noexcept;
enum class InputRefusal : std::uint8_t {
  InvalidPolicy,
  InvalidProfile,
  ProfileRuntimeUnsupported,
  InvalidNow,
  ProfileFromFuture,
  ProfileStale,
  TooManyReports,
  InvalidReport,
  ControlsOnlyReport,
  QualificationIdReuse,
  TooManyTimings,
  UnboundTiming,
  DuplicateTiming
};
[[nodiscard]] std::string_view label(InputRefusal) noexcept;
enum class SessionRefusal : std::uint8_t {
  TooManyExports,
  InvalidExport,
  SessionIdConflict
};
[[nodiscard]] std::string_view label(SessionRefusal) noexcept;
enum class SessionAttestation : std::uint8_t { SelfReportedUnauthenticated };
[[nodiscard]] std::string_view label(SessionAttestation) noexcept;
enum class SessionIdentity : std::uint8_t { DeclaredNonceNotDistinctWork };
[[nodiscard]] std::string_view label(SessionIdentity) noexcept;
enum class Deduplication : std::uint8_t { ExactBytesWithinOneCallOnly };
[[nodiscard]] std::string_view label(Deduplication) noexcept;
enum class SessionBinding : std::uint8_t {
  UnboundNoWorkloadProfileHardwareOrTime
};
[[nodiscard]] std::string_view label(SessionBinding) noexcept;
enum class HostWall : std::uint8_t {
  CumulativeLowerBoundMeasuredTerminalsOnly
};
[[nodiscard]] std::string_view label(HostWall) noexcept;
enum class SessionCompleteness : std::uint8_t {
  ExcludedAndUnknownCostsUnbounded
};
[[nodiscard]] std::string_view label(SessionCompleteness) noexcept;
enum class NotRecorded : std::uint8_t { NotRecorded };
[[nodiscard]] std::string_view label(NotRecorded) noexcept;
class Decimal {
 public:
  explicit Decimal(std::uint64_t v = 0) : value_(v) {}
  [[nodiscard]] std::uint64_t value() const noexcept { return value_; }
  bool operator==(const Decimal&) const = default;

 private:
  std::uint64_t value_;
};
}  // namespace akavion::protocol::assessment
