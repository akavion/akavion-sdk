#pragma once
#include "akavion/protocol/assessment_response.h"
#include "historical_json.h"
namespace akavion::protocol::assessment_response_detail {
using historical_detail::Field;
template <class T>
struct Record;
template <class T>
struct Enum;
template <class T>
struct Tagged;
template <>
struct Enum<calibration::Coverage> {
  static constexpr std::array values{
      calibration::Coverage::AllRegisteredTerminal,
      calibration::Coverage::UnknownPresent,
      calibration::Coverage::DamagedPresent};
};
template <>
struct Enum<::akavion::protocol::assessment::BaselineReason> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::BaselineReason::InputRefused,
      ::akavion::protocol::assessment::BaselineReason::NoCandidatePermitted,
      ::akavion::protocol::assessment::BaselineReason::NoEligibleCandidate,
      ::akavion::protocol::assessment::BaselineReason::
          BreakEvenEvidenceUnavailable};
};
template <>
struct Enum<::akavion::protocol::assessment::BindingMismatch> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::BindingMismatch::ProfileId,
      ::akavion::protocol::assessment::BindingMismatch::Stack,
      ::akavion::protocol::assessment::BindingMismatch::Device,
      ::akavion::protocol::assessment::BindingMismatch::WeightSync};
};
template <>
struct Enum<::akavion::protocol::assessment::ProfileContradiction> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::ProfileContradiction::Iterations,
      ::akavion::protocol::assessment::ProfileContradiction::GenerationGeometry,
      ::akavion::protocol::assessment::ProfileContradiction::Loss,
      ::akavion::protocol::assessment::ProfileContradiction::Beta,
      ::akavion::protocol::assessment::ProfileContradiction::EntropyBonus,
      ::akavion::protocol::assessment::ProfileContradiction::Precision,
      ::akavion::protocol::assessment::ProfileContradiction::Architecture,
      ::akavion::protocol::assessment::ProfileContradiction::ModelClass,
      ::akavion::protocol::assessment::ProfileContradiction::Family,
      ::akavion::protocol::assessment::ProfileContradiction::CustomForward,
      ::akavion::protocol::assessment::ProfileContradiction::LossKernel,
      ::akavion::protocol::assessment::ProfileContradiction::EngineCorrection,
      ::akavion::protocol::assessment::ProfileContradiction::
          UnrecognizedTrainerSource,
      ::akavion::protocol::assessment::ProfileContradiction::StochasticForward,
      ::akavion::protocol::assessment::ProfileContradiction::
          NoEngineMismatchCorrection,
      ::akavion::protocol::assessment::ProfileContradiction::
          MisalignedGeneration,
      ::akavion::protocol::assessment::ProfileContradiction::
          UnsupportedLossType,
      ::akavion::protocol::assessment::ProfileContradiction::UnknownRatioMode,
      ::akavion::protocol::assessment::ProfileContradiction::MultiProcess,
      ::akavion::protocol::assessment::ProfileContradiction::PackingLoss,
      ::akavion::protocol::assessment::ProfileContradiction::
          PackingCorrectionLevel,
      ::akavion::protocol::assessment::ProfileContradiction::
          PackingAccumulation,
      ::akavion::protocol::assessment::ProfileContradiction::PackingDevices};
};
template <>
struct Enum<::akavion::protocol::assessment::NumericalMismatch> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::NumericalMismatch::Method,
      ::akavion::protocol::assessment::NumericalMismatch::Floor,
      ::akavion::protocol::assessment::NumericalMismatch::Allowance};
};
template <>
struct Enum<::akavion::protocol::assessment::RuleClassification> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::RuleClassification::
          DeclaredExactOverRealsNotCertified,
      ::akavion::protocol::assessment::RuleClassification::
          ExperimentalGuardedUnproved};
};
template <>
struct Enum<::akavion::protocol::assessment::NotEvaluated> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::NotEvaluated::NotEvaluated};
};
template <>
struct Enum<::akavion::protocol::assessment::TimeToScore> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::TimeToScore::
          UnsupportedNoOutcomeEvidence};
};
template <>
struct Enum<::akavion::protocol::assessment::CostCompleteness> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::CostCompleteness::
          VisibleReportsOnlyIncomplete};
};
template <>
struct Enum<::akavion::protocol::assessment::ProgressScope> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::ProgressScope::
          DiscardedNotTrainingProgress};
};
template <>
struct Enum<::akavion::protocol::assessment::UnavailableTiming> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::UnavailableTiming::NotRequested,
      ::akavion::protocol::assessment::UnavailableTiming::OutOfRange};
};
template <>
struct Enum<::akavion::protocol::assessment::ResponseSchema> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::ResponseSchema::V1,
      ::akavion::protocol::assessment::ResponseSchema::V2};
};
template <>
struct Enum<::akavion::protocol::assessment::Evidence> {
  static constexpr std::array values{::akavion::protocol::assessment::Evidence::
                                         SelfReportedInputsAssessedNotExecuted};
};
template <>
struct Enum<::akavion::protocol::assessment::Authority> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Authority::NoneNonRunnable};
};
template <>
struct Enum<::akavion::protocol::assessment::AlgorithmIr> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::AlgorithmIr::NotImported};
};
template <>
struct Enum<::akavion::protocol::assessment::Relaxations> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Relaxations::NotSupported};
};
template <>
struct Enum<::akavion::protocol::assessment::Comparison> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Comparison::NotComparable};
};
template <>
struct Enum<::akavion::protocol::assessment::Implementation> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Implementation::CpuTestedOnly};
};
template <>
struct Enum<::akavion::protocol::assessment::ProductPath> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::ProductPath::UnvalidatedCudaVllm};
};
template <>
struct Enum<::akavion::protocol::assessment::Attestation> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Attestation::SelfReported};
};
template <>
struct Enum<::akavion::protocol::assessment::GpuTime> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::GpuTime::NotMeasured};
};
template <>
struct Enum<::akavion::protocol::assessment::DeviceOccupancy> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::DeviceOccupancy::NotGpuTime};
};
template <>
struct Enum<::akavion::protocol::assessment::InputRefusal> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::InputRefusal::InvalidPolicy,
      ::akavion::protocol::assessment::InputRefusal::InvalidProfile,
      ::akavion::protocol::assessment::InputRefusal::ProfileRuntimeUnsupported,
      ::akavion::protocol::assessment::InputRefusal::InvalidNow,
      ::akavion::protocol::assessment::InputRefusal::ProfileFromFuture,
      ::akavion::protocol::assessment::InputRefusal::ProfileStale,
      ::akavion::protocol::assessment::InputRefusal::TooManyReports,
      ::akavion::protocol::assessment::InputRefusal::InvalidReport,
      ::akavion::protocol::assessment::InputRefusal::ControlsOnlyReport,
      ::akavion::protocol::assessment::InputRefusal::QualificationIdReuse,
      ::akavion::protocol::assessment::InputRefusal::TooManyTimings,
      ::akavion::protocol::assessment::InputRefusal::UnboundTiming,
      ::akavion::protocol::assessment::InputRefusal::DuplicateTiming};
};
template <>
struct Enum<::akavion::protocol::assessment::SessionRefusal> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::SessionRefusal::TooManyExports,
      ::akavion::protocol::assessment::SessionRefusal::InvalidExport,
      ::akavion::protocol::assessment::SessionRefusal::SessionIdConflict};
};
template <>
struct Enum<::akavion::protocol::assessment::SessionAttestation> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::SessionAttestation::
          SelfReportedUnauthenticated};
};
template <>
struct Enum<::akavion::protocol::assessment::SessionIdentity> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::SessionIdentity::
          DeclaredNonceNotDistinctWork};
};
template <>
struct Enum<::akavion::protocol::assessment::Deduplication> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::Deduplication::
          ExactBytesWithinOneCallOnly};
};
template <>
struct Enum<::akavion::protocol::assessment::SessionBinding> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::SessionBinding::
          UnboundNoWorkloadProfileHardwareOrTime};
};
template <>
struct Enum<::akavion::protocol::assessment::HostWall> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::HostWall::
          CumulativeLowerBoundMeasuredTerminalsOnly};
};
template <>
struct Enum<::akavion::protocol::assessment::SessionCompleteness> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::SessionCompleteness::
          ExcludedAndUnknownCostsUnbounded};
};
template <>
struct Enum<::akavion::protocol::assessment::NotRecorded> {
  static constexpr std::array values{
      ::akavion::protocol::assessment::NotRecorded::NotRecorded};
};
template <>
struct Record<::akavion::protocol::assessment::Contract> {
  using T = ::akavion::protocol::assessment::Contract;
  static constexpr auto fields = std::tuple{
      Field{"policy", &T::policy}, Field{"algorithm_ir", &T::algorithm_ir},
      Field{"relaxations", &T::relaxations},
      Field{"comparison", &T::comparison}};
};
template <>
struct Record<::akavion::protocol::assessment::SessionScopes> {
  using T = ::akavion::protocol::assessment::SessionScopes;
  static constexpr auto fields =
      std::tuple{Field{"attestation", &T::attestation},
                 Field{"identity", &T::identity},
                 Field{"deduplication", &T::deduplication},
                 Field{"binding", &T::binding},
                 Field{"host_wall", &T::host_wall},
                 Field{"completeness", &T::completeness},
                 Field{"gpu_time", &T::gpu_time},
                 Field{"work_counts", &T::work_counts}};
};
template <>
struct Record<::akavion::protocol::assessment::KindTotals> {
  using T = ::akavion::protocol::assessment::KindTotals;
  static constexpr auto fields = std::tuple{
      Field{"succeeded", &T::succeeded},
      Field{"failed_before_launch_attempt", &T::failed_before_launch_attempt},
      Field{"failed_after_launch_attempt", &T::failed_after_launch_attempt},
      Field{"interrupted", &T::interrupted},
      Field{"timeout", &T::timeout},
      Field{"unknown_no_terminal", &T::unknown_no_terminal},
      Field{"host_wall_out_of_range", &T::host_wall_out_of_range},
      Field{"terminal", &T::terminal},
      Field{"measured", &T::measured},
      Field{"measured_host_wall_us_sum", &T::measured_host_wall_us_sum}};
};
template <>
struct Record<::akavion::protocol::assessment::CalibrationTally> {
  using T = ::akavion::protocol::assessment::CalibrationTally;
  static constexpr auto fields =
      std::tuple{Field{"cumulative_host_wall_us", &T::cumulative_host_wall_us},
                 Field{"factory_builds", &T::factory_builds},
                 Field{"optimizer_steps", &T::optimizer_steps},
                 Field{"bound_reports", &T::bound_reports},
                 Field{"completeness", &T::completeness},
                 Field{"progress", &T::progress},
                 Field{"device_occupancy", &T::device_occupancy}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Decision::Baseline> {
  static constexpr std::string_view kind = "baseline";
};
template <>
struct Record<::akavion::protocol::assessment::Decision::Baseline> {
  using T = ::akavion::protocol::assessment::Decision::Baseline;
  static constexpr auto fields = std::tuple{Field{"reason", &T::reason}};
};
template <>
struct Tagged<::akavion::protocol::assessment::InputStatus::Accepted> {
  static constexpr std::string_view kind = "accepted";
};
template <>
struct Record<::akavion::protocol::assessment::InputStatus::Accepted> {
  using T = ::akavion::protocol::assessment::InputStatus::Accepted;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::InputStatus::Refused> {
  static constexpr std::string_view kind = "refused";
};
template <>
struct Record<::akavion::protocol::assessment::InputStatus::Refused> {
  using T = ::akavion::protocol::assessment::InputStatus::Refused;
  static constexpr auto fields = std::tuple{Field{"reason", &T::reason}};
};
template <>
struct Tagged<::akavion::protocol::assessment::NumericalScope::NotAssessed> {
  static constexpr std::string_view kind = "not_assessed";
};
template <>
struct Record<::akavion::protocol::assessment::NumericalScope::NotAssessed> {
  using T = ::akavion::protocol::assessment::NumericalScope::NotAssessed;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::NumericalScope::FixedWorkRegion> {
  static constexpr std::string_view kind = "fixed_work_region";
};
template <>
struct Record<
    ::akavion::protocol::assessment::NumericalScope::FixedWorkRegion> {
  using T = ::akavion::protocol::assessment::NumericalScope::FixedWorkRegion;
  static constexpr auto fields =
      std::tuple{Field{"method", &T::method}, Field{"verdict", &T::verdict}};
};
template <>
struct Tagged<::akavion::protocol::assessment::PerformanceScope::NotAssessed> {
  static constexpr std::string_view kind = "not_assessed";
};
template <>
struct Record<::akavion::protocol::assessment::PerformanceScope::NotAssessed> {
  using T = ::akavion::protocol::assessment::PerformanceScope::NotAssessed;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::PerformanceScope::
                  FixedWorkRegionEmpiricalPaired> {
  static constexpr std::string_view kind = "fixed_work_region_empirical_paired";
};
template <>
struct Record<::akavion::protocol::assessment::PerformanceScope::
                  FixedWorkRegionEmpiricalPaired> {
  using T = ::akavion::protocol::assessment::PerformanceScope::
      FixedWorkRegionEmpiricalPaired;
  static constexpr auto fields =
      std::tuple{Field{"pairs", &T::pairs}, Field{"median_ppm", &T::median_ppm},
                 Field{"worst_ppm", &T::worst_ppm}};
};
template <>
struct Tagged<::akavion::protocol::assessment::AbsoluteTiming::NotAssessed> {
  static constexpr std::string_view kind = "not_assessed";
};
template <>
struct Record<::akavion::protocol::assessment::AbsoluteTiming::NotAssessed> {
  using T = ::akavion::protocol::assessment::AbsoluteTiming::NotAssessed;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::AbsoluteTiming::Unavailable> {
  static constexpr std::string_view kind = "unavailable";
};
template <>
struct Record<::akavion::protocol::assessment::AbsoluteTiming::Unavailable> {
  using T = ::akavion::protocol::assessment::AbsoluteTiming::Unavailable;
  static constexpr auto fields = std::tuple{Field{"cause", &T::cause}};
};
template <>
struct Tagged<::akavion::protocol::assessment::AbsoluteTiming::Observed> {
  static constexpr std::string_view kind = "observed";
};
template <>
struct Record<::akavion::protocol::assessment::AbsoluteTiming::Observed> {
  using T = ::akavion::protocol::assessment::AbsoluteTiming::Observed;
  static constexpr auto fields = std::tuple{
      Field{"pairs", &T::pairs},
      Field{"window_steps", &T::window_steps},
      Field{"baseline_lower_median_ns", &T::baseline_lower_median_ns},
      Field{"candidate_lower_median_ns", &T::candidate_lower_median_ns},
      Field{"saving_lower_median_ns", &T::saving_lower_median_ns},
      Field{"worst_saving_ns", &T::worst_saving_ns}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::InputRefused> {
  static constexpr std::string_view kind = "input_refused";
};
template <>
struct Record<::akavion::protocol::assessment::Status::InputRefused> {
  using T = ::akavion::protocol::assessment::Status::InputRefused;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::NotPermitted> {
  static constexpr std::string_view kind = "not_permitted";
};
template <>
struct Record<::akavion::protocol::assessment::Status::NotPermitted> {
  using T = ::akavion::protocol::assessment::Status::NotPermitted;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::NoReport> {
  static constexpr std::string_view kind = "no_report";
};
template <>
struct Record<::akavion::protocol::assessment::Status::NoReport> {
  using T = ::akavion::protocol::assessment::Status::NoReport;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ConflictingReports> {
  static constexpr std::string_view kind = "conflicting_reports";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ConflictingReports> {
  using T = ::akavion::protocol::assessment::Status::ConflictingReports;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ProfileBindingMismatch> {
  static constexpr std::string_view kind = "profile_binding_mismatch";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ProfileBindingMismatch> {
  using T = ::akavion::protocol::assessment::Status::ProfileBindingMismatch;
  static constexpr auto fields = std::tuple{Field{"field", &T::field}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ReportTimeOutOfRange> {
  static constexpr std::string_view kind = "report_time_out_of_range";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ReportTimeOutOfRange> {
  using T = ::akavion::protocol::assessment::Status::ReportTimeOutOfRange;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ReportPredatesProfile> {
  static constexpr std::string_view kind = "report_predates_profile";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ReportPredatesProfile> {
  using T = ::akavion::protocol::assessment::Status::ReportPredatesProfile;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ReportFromFuture> {
  static constexpr std::string_view kind = "report_from_future";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ReportFromFuture> {
  using T = ::akavion::protocol::assessment::Status::ReportFromFuture;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::GeometryExceedsHorizon> {
  static constexpr std::string_view kind = "geometry_exceeds_horizon";
};
template <>
struct Record<::akavion::protocol::assessment::Status::GeometryExceedsHorizon> {
  using T = ::akavion::protocol::assessment::Status::GeometryExceedsHorizon;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ReportNotPositive> {
  static constexpr std::string_view kind = "report_not_positive";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ReportNotPositive> {
  using T = ::akavion::protocol::assessment::Status::ReportNotPositive;
  static constexpr auto fields =
      std::tuple{Field{"verdict", &T::verdict}, Field{"reason", &T::reason}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::ProfileContradiction> {
  static constexpr std::string_view kind = "profile_contradiction";
};
template <>
struct Record<::akavion::protocol::assessment::Status::ProfileContradiction> {
  using T = ::akavion::protocol::assessment::Status::ProfileContradiction;
  static constexpr auto fields =
      std::tuple{Field{"contradiction", &T::contradiction}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::NumericsOutsidePolicy> {
  static constexpr std::string_view kind = "numerics_outside_policy";
};
template <>
struct Record<::akavion::protocol::assessment::Status::NumericsOutsidePolicy> {
  using T = ::akavion::protocol::assessment::Status::NumericsOutsidePolicy;
  static constexpr auto fields = std::tuple{Field{"mismatch", &T::mismatch}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::TimingNotRequested> {
  static constexpr std::string_view kind = "timing_not_requested";
};
template <>
struct Record<::akavion::protocol::assessment::Status::TimingNotRequested> {
  using T = ::akavion::protocol::assessment::Status::TimingNotRequested;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::TimingOutOfRange> {
  static constexpr std::string_view kind = "timing_out_of_range";
};
template <>
struct Record<::akavion::protocol::assessment::Status::TimingOutOfRange> {
  using T = ::akavion::protocol::assessment::Status::TimingOutOfRange;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::Status::InsufficientTimingPairs> {
  static constexpr std::string_view kind = "insufficient_timing_pairs";
};
template <>
struct Record<
    ::akavion::protocol::assessment::Status::InsufficientTimingPairs> {
  using T = ::akavion::protocol::assessment::Status::InsufficientTimingPairs;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::Status::NoMeasuredRegionBenefit> {
  static constexpr std::string_view kind = "no_measured_region_benefit";
};
template <>
struct Record<
    ::akavion::protocol::assessment::Status::NoMeasuredRegionBenefit> {
  using T = ::akavion::protocol::assessment::Status::NoMeasuredRegionBenefit;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::Status::BelowCustomerSavingThreshold> {
  static constexpr std::string_view kind = "below_customer_saving_threshold";
};
template <>
struct Record<
    ::akavion::protocol::assessment::Status::BelowCustomerSavingThreshold> {
  using T =
      ::akavion::protocol::assessment::Status::BelowCustomerSavingThreshold;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Status::MeasuredRegionOnly> {
  static constexpr std::string_view kind = "measured_region_only";
};
template <>
struct Record<::akavion::protocol::assessment::Status::MeasuredRegionOnly> {
  using T = ::akavion::protocol::assessment::Status::MeasuredRegionOnly;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Sessions::NoExports> {
  static constexpr std::string_view kind = "no_exports";
};
template <>
struct Record<::akavion::protocol::assessment::Sessions::NoExports> {
  using T = ::akavion::protocol::assessment::Sessions::NoExports;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::Sessions::Refused> {
  static constexpr std::string_view kind = "refused";
};
template <>
struct Record<::akavion::protocol::assessment::Sessions::Refused> {
  using T = ::akavion::protocol::assessment::Sessions::Refused;
  static constexpr auto fields = std::tuple{Field{"reason", &T::reason}};
};
template <>
struct Tagged<::akavion::protocol::assessment::Sessions::Accepted> {
  static constexpr std::string_view kind = "accepted";
};
template <>
struct Record<::akavion::protocol::assessment::Sessions::Accepted> {
  using T = ::akavion::protocol::assessment::Sessions::Accepted;
  static constexpr auto fields = std::tuple{
      Field{"submitted", &T::submitted},
      Field{"unique_sessions", &T::unique_sessions},
      Field{"exact_duplicates", &T::exact_duplicates},
      Field{"profile_run", &T::profile_run},
      Field{"qualify_run", &T::qualify_run},
      Field{"unknown_reservation_missing", &T::unknown_reservation_missing},
      Field{"damaged", &T::damaged},
      Field{"reserved", &T::reserved},
      Field{"coverage", &T::coverage},
      Field{"scopes", &T::scopes}};
};
template <>
struct Record<::akavion::protocol::assessment::Slot> {
  using T = ::akavion::protocol::assessment::Slot;
  static constexpr auto fields =
      std::tuple{Field{"status", &T::status},
                 Field{"exact_over_reals", &T::exact_over_reals},
                 Field{"numerical", &T::numerical},
                 Field{"performance", &T::performance},
                 Field{"absolute_timing", &T::absolute_timing},
                 Field{"outcome", &T::outcome},
                 Field{"long_horizon", &T::long_horizon},
                 Field{"time_to_score", &T::time_to_score},
                 Field{"implementation", &T::implementation},
                 Field{"product_path", &T::product_path},
                 Field{"attestation", &T::attestation},
                 Field{"gpu_time", &T::gpu_time}};
};
template <>
struct Record<::akavion::protocol::assessment::Candidates> {
  using T = ::akavion::protocol::assessment::Candidates;
  static constexpr auto fields = std::tuple{
      Field{"rescore_fusion", &T::rescore_fusion},
      Field{"row_packing", &T::row_packing}, Field{"composed", &T::composed}};
};
template <>
struct Record<::akavion::protocol::assessment::Response> {
  using T = ::akavion::protocol::assessment::Response;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"request_sha256", &T::request_sha256},
                 Field{"issued_at", &T::issued_at},
                 Field{"expires_at", &T::expires_at},
                 Field{"evidence", &T::evidence},
                 Field{"authority", &T::authority},
                 Field{"contract", &T::contract},
                 Field{"decision", &T::decision},
                 Field{"input", &T::input},
                 Field{"candidates", &T::candidates},
                 Field{"calibration", &T::calibration},
                 Field{"sessions", &T::sessions}};
};
template <>
struct Record<::akavion::protocol::assessment::ResponseV2> {
  using T = ::akavion::protocol::assessment::ResponseV2;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"request_sha256", &T::request_sha256},
                 Field{"issued_at", &T::issued_at},
                 Field{"expires_at", &T::expires_at},
                 Field{"evidence", &T::evidence},
                 Field{"authority", &T::authority},
                 Field{"contract", &T::contract},
                 Field{"decision", &T::decision},
                 Field{"input", &T::input},
                 Field{"candidates", &T::candidates},
                 Field{"calibration", &T::calibration},
                 Field{"sessions", &T::sessions},
                 Field{"measurement", &T::measurement}};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::measurement::ScreenKind::NotAssessed> {
  static constexpr std::string_view kind = "not_assessed";
};
template <>
struct Record<
    ::akavion::protocol::assessment::measurement::ScreenKind::NotAssessed> {
  using T =
      ::akavion::protocol::assessment::measurement::ScreenKind::NotAssessed;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::measurement::ScreenKind::NotRequested> {
  static constexpr std::string_view kind = "not_requested";
};
template <>
struct Record<
    ::akavion::protocol::assessment::measurement::ScreenKind::NotRequested> {
  using T =
      ::akavion::protocol::assessment::measurement::ScreenKind::NotRequested;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::measurement::ScreenKind::EvidencePresent> {
  static constexpr std::string_view kind = "evidence_present";
};
template <>
struct Record<
    ::akavion::protocol::assessment::measurement::ScreenKind::EvidencePresent> {
  using T =
      ::akavion::protocol::assessment::measurement::ScreenKind::EvidencePresent;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<
    ::akavion::protocol::assessment::measurement::ScreenKind::Contradicted> {
  static constexpr std::string_view kind = "contradicted";
};
template <>
struct Record<
    ::akavion::protocol::assessment::measurement::ScreenKind::Contradicted> {
  using T =
      ::akavion::protocol::assessment::measurement::ScreenKind::Contradicted;
  static constexpr auto fields =
      std::tuple{Field{"contradiction", &T::contradiction}};
};
template <>
struct Tagged<::akavion::protocol::assessment::measurement::ScreenKind::
                  NoObservedContradiction> {
  static constexpr std::string_view kind = "no_observed_contradiction";
};
template <>
struct Record<::akavion::protocol::assessment::measurement::ScreenKind::
                  NoObservedContradiction> {
  using T = ::akavion::protocol::assessment::measurement::ScreenKind::
      NoObservedContradiction;
  static constexpr auto fields = std::tuple{};
};
template <>
struct Tagged<::akavion::protocol::assessment::measurement::Proposal::Qualify> {
  static constexpr std::string_view kind = "qualify";
};
template <>
struct Record<::akavion::protocol::assessment::measurement::Proposal::Qualify> {
  using T = ::akavion::protocol::assessment::measurement::Proposal::Qualify;
  static constexpr auto fields = std::tuple{Field{"bundle", &T::bundle}};
};
template <>
struct Tagged<::akavion::protocol::assessment::measurement::Proposal::None> {
  static constexpr std::string_view kind = "none";
};
template <>
struct Record<::akavion::protocol::assessment::measurement::Proposal::None> {
  using T = ::akavion::protocol::assessment::measurement::Proposal::None;
  static constexpr auto fields = std::tuple{Field{"reason", &T::reason}};
};
template <>
struct Record<::akavion::protocol::assessment::measurement::Screen> {
  using T = ::akavion::protocol::assessment::measurement::Screen;
  static constexpr auto fields = std::tuple{
      Field{"rescore_fusion", &T::rescore_fusion},
      Field{"row_packing", &T::row_packing}, Field{"composed", &T::composed}};
};
template <>
struct Record<::akavion::protocol::assessment::measurement::Measurement> {
  using T = ::akavion::protocol::assessment::measurement::Measurement;
  static constexpr auto fields =
      std::tuple{Field{"authority", &T::authority}, Field{"screen", &T::screen},
                 Field{"proposal", &T::proposal}};
};
}  // namespace akavion::protocol::assessment_response_detail
