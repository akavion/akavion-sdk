#pragma once
#include <utility>

#include "akavion/protocol/measurement_response.h"
namespace akavion::protocol::assessment {
// Owned, mutable wire DTOs. Union payloads are std::variant alternatives; all
// fields, including nullable members, are required in object-form decoding.
// Untrusted DTO assignment offers the ordinary member/container guarantees.
// Library allocation failures may throw std::bad_alloc; process/FFI callers
// must contain exceptions separately from expected artifact diagnostics.

inline constexpr std::size_t max_response_bytes = 16384;
struct Contract {
  PolicyScope policy{};
  AlgorithmIr algorithm_ir{};
  Relaxations relaxations{};
  Comparison comparison{};
  bool operator==(const Contract&) const = default;
};
struct SessionScopes {
  SessionAttestation attestation{};
  SessionIdentity identity{};
  Deduplication deduplication{};
  SessionBinding binding{};
  HostWall host_wall{};
  SessionCompleteness completeness{};
  NotRecorded gpu_time{};
  NotRecorded work_counts{};
  bool operator==(const SessionScopes&) const = default;
};
struct KindTotals {
  std::uint64_t succeeded{};
  std::uint64_t failed_before_launch_attempt{};
  std::uint64_t failed_after_launch_attempt{};
  std::uint64_t interrupted{};
  std::uint64_t timeout{};
  std::uint64_t unknown_no_terminal{};
  std::uint64_t host_wall_out_of_range{};
  std::uint64_t terminal{};
  std::uint64_t measured{};
  std::optional<Decimal> measured_host_wall_us_sum{};
  bool operator==(const KindTotals&) const = default;
};
struct CalibrationTally {
  Decimal cumulative_host_wall_us{};
  Decimal factory_builds{};
  Decimal optimizer_steps{};
  std::uint64_t bound_reports{};
  CostCompleteness completeness{};
  ProgressScope progress{};
  DeviceOccupancy device_occupancy{};
  bool operator==(const CalibrationTally&) const = default;
};
struct Decision {
  struct Baseline {
    BaselineReason reason{};
    bool operator==(const Baseline&) const = default;
  };
  using Value = std::variant<Baseline>;
  Value value{Baseline{BaselineReason{}}};
  bool operator==(const Decision&) const = default;
};
struct InputStatus {
  struct Accepted {
    bool operator==(const Accepted&) const = default;
  };
  struct Refused {
    InputRefusal reason{};
    bool operator==(const Refused&) const = default;
  };
  using Value = std::variant<Accepted, Refused>;
  Value value{};
  bool operator==(const InputStatus&) const = default;
};
struct NumericalScope {
  struct NotAssessed {
    bool operator==(const NotAssessed&) const = default;
  };
  struct FixedWorkRegion {
    qualification::Method method{};
    qualification::Verdict verdict{};
    bool operator==(const FixedWorkRegion&) const = default;
  };
  using Value = std::variant<NotAssessed, FixedWorkRegion>;
  Value value{};
  bool operator==(const NumericalScope&) const = default;
};
struct PerformanceScope {
  struct NotAssessed {
    bool operator==(const NotAssessed&) const = default;
  };
  struct FixedWorkRegionEmpiricalPaired {
    std::uint64_t pairs{};
    std::int64_t median_ppm{};
    std::int64_t worst_ppm{};
    bool operator==(const FixedWorkRegionEmpiricalPaired&) const = default;
  };
  using Value = std::variant<NotAssessed, FixedWorkRegionEmpiricalPaired>;
  Value value{};
  bool operator==(const PerformanceScope&) const = default;
};
struct AbsoluteTiming {
  struct NotAssessed {
    bool operator==(const NotAssessed&) const = default;
  };
  struct Unavailable {
    UnavailableTiming cause{};
    bool operator==(const Unavailable&) const = default;
  };
  struct Observed {
    std::uint64_t pairs{};
    std::uint64_t window_steps{};
    std::uint64_t baseline_lower_median_ns{};
    std::uint64_t candidate_lower_median_ns{};
    std::int64_t saving_lower_median_ns{};
    std::int64_t worst_saving_ns{};
    bool operator==(const Observed&) const = default;
  };
  using Value = std::variant<NotAssessed, Unavailable, Observed>;
  Value value{};
  bool operator==(const AbsoluteTiming&) const = default;
};
struct Status {
  struct InputRefused {
    bool operator==(const InputRefused&) const = default;
  };
  struct NotPermitted {
    bool operator==(const NotPermitted&) const = default;
  };
  struct NoReport {
    bool operator==(const NoReport&) const = default;
  };
  struct ConflictingReports {
    bool operator==(const ConflictingReports&) const = default;
  };
  struct ProfileBindingMismatch {
    BindingMismatch field{};
    bool operator==(const ProfileBindingMismatch&) const = default;
  };
  struct ReportTimeOutOfRange {
    bool operator==(const ReportTimeOutOfRange&) const = default;
  };
  struct ReportPredatesProfile {
    bool operator==(const ReportPredatesProfile&) const = default;
  };
  struct ReportFromFuture {
    bool operator==(const ReportFromFuture&) const = default;
  };
  struct GeometryExceedsHorizon {
    bool operator==(const GeometryExceedsHorizon&) const = default;
  };
  struct ReportNotPositive {
    qualification::Verdict verdict{};
    qualification::Reason reason{};
    bool operator==(const ReportNotPositive&) const = default;
  };
  struct ProfileContradiction {
    ::akavion::protocol::assessment::ProfileContradiction contradiction{};
    bool operator==(const ProfileContradiction&) const = default;
  };
  struct NumericsOutsidePolicy {
    NumericalMismatch mismatch{};
    bool operator==(const NumericsOutsidePolicy&) const = default;
  };
  struct TimingNotRequested {
    bool operator==(const TimingNotRequested&) const = default;
  };
  struct TimingOutOfRange {
    bool operator==(const TimingOutOfRange&) const = default;
  };
  struct InsufficientTimingPairs {
    bool operator==(const InsufficientTimingPairs&) const = default;
  };
  struct NoMeasuredRegionBenefit {
    bool operator==(const NoMeasuredRegionBenefit&) const = default;
  };
  struct BelowCustomerSavingThreshold {
    bool operator==(const BelowCustomerSavingThreshold&) const = default;
  };
  struct MeasuredRegionOnly {
    bool operator==(const MeasuredRegionOnly&) const = default;
  };
  using Value = std::variant<
      InputRefused, NotPermitted, NoReport, ConflictingReports,
      ProfileBindingMismatch, ReportTimeOutOfRange, ReportPredatesProfile,
      ReportFromFuture, GeometryExceedsHorizon, ReportNotPositive,
      ProfileContradiction, NumericsOutsidePolicy, TimingNotRequested,
      TimingOutOfRange, InsufficientTimingPairs, NoMeasuredRegionBenefit,
      BelowCustomerSavingThreshold, MeasuredRegionOnly>;
  Value value{};
  bool operator==(const Status&) const = default;
};
struct Sessions {
  struct NoExports {
    bool operator==(const NoExports&) const = default;
  };
  struct Refused {
    SessionRefusal reason{};
    bool operator==(const Refused&) const = default;
  };
  struct Accepted {
    std::uint64_t submitted{};
    std::uint64_t unique_sessions{};
    std::uint64_t exact_duplicates{};
    KindTotals profile_run{};
    KindTotals qualify_run{};
    std::uint64_t unknown_reservation_missing{};
    std::uint64_t damaged{};
    std::uint64_t reserved{};
    calibration::Coverage coverage{};
    SessionScopes scopes{};
    bool operator==(const Accepted&) const = default;
  };
  using Value = std::variant<NoExports, Refused, Accepted>;
  Value value{};
  bool operator==(const Sessions&) const = default;
};
struct Slot {
  Status status{};
  RuleClassification exact_over_reals{};
  NumericalScope numerical{};
  PerformanceScope performance{};
  AbsoluteTiming absolute_timing{};
  NotEvaluated outcome{};
  NotEvaluated long_horizon{};
  TimeToScore time_to_score{};
  Implementation implementation{};
  ProductPath product_path{};
  Attestation attestation{};
  GpuTime gpu_time{};
  bool operator==(const Slot&) const = default;
};
struct Candidates {
  Slot rescore_fusion{};
  Slot row_packing{};
  Slot composed{};
  bool operator==(const Candidates&) const = default;
};
struct Response {
  ResponseSchema schema{};
  std::string request_id{};
  std::string request_sha256{};
  std::uint64_t issued_at{};
  std::uint64_t expires_at{};
  Evidence evidence{};
  Authority authority{};
  Contract contract{};
  Decision decision{};
  InputStatus input{};
  Candidates candidates{};
  std::optional<CalibrationTally> calibration{};
  Sessions sessions{};
  bool operator==(const Response&) const = default;
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
struct ResponseV2 {
  [[nodiscard]] static ResponseV2 from_response(Response,
                                                measurement::Measurement);
  ResponseSchema schema{};
  std::string request_id{};
  std::string request_sha256{};
  std::uint64_t issued_at{};
  std::uint64_t expires_at{};
  Evidence evidence{};
  Authority authority{};
  Contract contract{};
  Decision decision{};
  InputStatus input{};
  Candidates candidates{};
  std::optional<CalibrationTally> calibration{};
  Sessions sessions{};
  measurement::Measurement measurement{};
  bool operator==(const ResponseV2&) const = default;
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
// Every getter borrows this owned, checked value until
// assignment/move/destruction. Advice grants no execution or selection
// authority. No unchecked construction. Copy assignment has the strong
// exception guarantee. Moved-from Advice supports destruction or reassignment;
// do not use its getters as an admitted value.
class Advice {
 public:
  Advice(const Advice&) = default;
  Advice(Advice&&) noexcept = default;
  Advice& operator=(Advice&&) noexcept = default;
  Advice& operator=(const Advice& other) {
    if (this != &other) {
      Advice copy(other);
      *this = std::move(copy);
    }
    return *this;
  }
  bool operator==(const Advice&) const = default;
  [[nodiscard]] const Response& response() const noexcept { return response_; }
  [[nodiscard]] const std::optional<measurement::Measurement>& measurement()
      const noexcept {
    return measurement_;
  }

 private:
  friend std::expected<Advice, Error> check_response(std::string_view,
                                                     std::string_view,
                                                     std::uint64_t);
  Advice(Response response, std::optional<measurement::Measurement> m)
      : response_(std::move(response)), measurement_(m) {}
  Response response_;
  std::optional<measurement::Measurement> measurement_;
};
// Checks public integrity only; conservative private contradiction refusals
// are not recomputed. Request admission and error precedence match R.
[[nodiscard]] std::expected<Advice, Error> check_response(
    std::string_view request, std::string_view response, std::uint64_t now);
// Bounded object-form derived-serde subset, no semantic validation. Standalone
// DTO decoding has the 16KiB response cap and JSON container depth <128;
// raw positional or overcap serde helpers are not ported. Named checker inputs
// already require canonical object bytes. Writers return compact bytes without
// LF, size cap or semantic validation; to_bytes adds LF and the wire size cap.
template <class T>
[[nodiscard]] std::expected<T, Error> decode_response_value(std::string_view);
template <class T>
[[nodiscard]] std::expected<std::string, Error> serialize_response_value(
    const T&);
}  // namespace akavion::protocol::assessment
