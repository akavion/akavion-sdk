#include <algorithm>
#include <limits>

#include "akavion/protocol/assessment_response.h"
#include "akavion/protocol/crypto.h"
#include "assessment_check_internal.h"
#include "assessment_response_json.h"
namespace akavion::protocol::assessment_check_detail {
using namespace assessment;
namespace q = qualification;
namespace p = profile;
namespace c = calibration;
constexpr std::uint64_t max_timestamp = 4'102'444'800;
std::optional<NumericalMismatch> numerical_mismatch(const Policy& policy,
                                                    const q::Numerics& n) {
  auto permission = n.method == q::Method::Bitwise ? policy.numerics.bitwise
                    : n.method == q::Method::DeterministicReplay
                        ? policy.numerics.deterministic_replay
                        : policy.numerics.native_floor;
  if (permission != Permission::Permitted) return NumericalMismatch::Method;
  if (n.method != q::Method::Bitwise) {
    if (!n.floor_factor_milli || !policy.numerics.max_floor_factor_milli ||
        *n.floor_factor_milli > *policy.numerics.max_floor_factor_milli)
      return NumericalMismatch::Floor;
    if (!n.allowance_ppb || !policy.numerics.max_allowance_ppb ||
        *n.allowance_ppb > *policy.numerics.max_allowance_ppb)
      return NumericalMismatch::Allowance;
  }
  return std::nullopt;
}
std::uint64_t sat_sub(std::uint64_t a, std::uint64_t b) {
  return a < b ? 0 : a - b;
}
std::pair<std::size_t, q::BoundTiming> bound_timing(
    const Request& req, std::string_view bytes,
    std::span<const q::Summary> reports) {
  // Request admission established a binding. Identify its exact summary first,
  // then require a successful parser result: a native crypto/allocation failure
  // must never look like an absent attachment or a domain refusal.
  auto evidence = checked(q::decode_value<q::TimingEvidence>(bytes));
  require(reports.size() == req.reports().size(), Error::InvalidArtifact);
  for (std::size_t i = 0; i < req.reports().size(); ++i) {
    if (reports[i].qualification_id != evidence.qualification_id) continue;
    const auto& raw = req.reports()[i];
    auto digest = crypto::sha256(std::span{
        reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()});
    require(digest.has_value(), Error::InvalidArtifact);
    auto hash = crypto::lower_hex(*digest);
    require(hash.has_value(), Error::InvalidArtifact);
    if (*hash == evidence.summary_sha256)
      return {i, checked(q::parse_bound(bytes, raw))};
  }
  throw Failure{Error::InvalidArtifact};
}
std::optional<InputRefusal> global_refusal(const Request& req,
                                           const p::ProfileSummary& profile,
                                           std::span<const q::Summary> reports,
                                           std::uint64_t issued) {
  if (profile.created_at == 0) return InputRefusal::InvalidProfile;
  if (profile.stack.runtime == p::Runtime::V030)
    return InputRefusal::ProfileRuntimeUnsupported;
  if (profile.created_at > std::min(issued + 30, max_timestamp))
    return InputRefusal::ProfileFromFuture;
  if (sat_sub(issued, profile.created_at) >
      req.policy().max_evidence_age_seconds)
    return InputRefusal::ProfileStale;
  for (const auto& r : reports)
    if (r.contract.bundle == q::Bundle::ControlsOnly)
      return InputRefusal::ControlsOnlyReport;
  for (std::size_t i = 0; i < reports.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (reports[i].qualification_id == reports[j].qualification_id)
        return InputRefusal::QualificationIdReuse;
  std::vector<std::size_t> seen;
  for (const auto& t : req.timings()) {
    const auto bound = bound_timing(req, t, reports);
    const auto i = bound.first;
    if (std::ranges::find(seen, i) != seen.end())
      return InputRefusal::DuplicateTiming;
    seen.push_back(i);
  }
  return std::nullopt;
}
void no_observations(const Slot& s) {
  require(is<NumericalScope::NotAssessed>(s.numerical) &&
          is<PerformanceScope::NotAssessed>(s.performance) &&
          is<AbsoluteTiming::NotAssessed>(s.absolute_timing));
}
struct Context {
  const Request& req;
  const p::ProfileSummary& profile;
  std::span<const q::Summary> reports;
  std::uint64_t issued;
};
bool bound_profile(const q::Summary& r, const p::ProfileSummary& p) {
  return r.profile_id == p.profile_id && r.stack == p.stack &&
         r.device == p.device &&
         r.scope.weight_sync == q::weight_sync_for_engine(p.method.weight_sync);
}
AbsoluteTiming absolute(const q::BoundTiming& t) {
  std::vector<std::uint64_t> b, c;
  std::vector<std::int64_t> s;
  for (const auto& pair : t.pairs()) {
    require(
        pair.baseline_ns <= static_cast<std::uint64_t>(
                                std::numeric_limits<std::int64_t>::max()) &&
            pair.candidate_ns <= static_cast<std::uint64_t>(
                                     std::numeric_limits<std::int64_t>::max()),
        Error::InvalidArtifact);
    b.push_back(pair.baseline_ns);
    c.push_back(pair.candidate_ns);
    s.push_back(static_cast<std::int64_t>(pair.baseline_ns) -
                static_cast<std::int64_t>(pair.candidate_ns));
  }
  std::ranges::sort(b);
  std::ranges::sort(c);
  std::ranges::sort(s);
  require(!b.empty(), Error::InvalidArtifact);
  auto lower = (b.size() - 1) / 2;
  return AbsoluteTiming{AbsoluteTiming::Observed{
      t.summary().timing.pairs, t.summary().contract.window_steps, b[lower],
      c[lower], s[lower], s[0]}};
}
void check_report(const Context& cx, const Slot& s, std::size_t index,
                  const q::Summary& r) {
  const int stage = std::visit(
      [&](const auto& status) -> int {
        using T = std::decay_t<decltype(status)>;
        if constexpr (std::same_as<T, Status::InputRefused> ||
                      std::same_as<T, Status::NotPermitted> ||
                      std::same_as<T, Status::NoReport> ||
                      std::same_as<T, Status::ConflictingReports>) {
          throw Failure{Error::BindingMismatch};
        } else if constexpr (std::same_as<T, Status::ProfileBindingMismatch>) {
          std::optional<BindingMismatch> e;
          if (r.profile_id != cx.profile.profile_id)
            e = BindingMismatch::ProfileId;
          else if (r.stack != cx.profile.stack)
            e = BindingMismatch::Stack;
          else if (r.device != cx.profile.device)
            e = BindingMismatch::Device;
          else if (r.scope.weight_sync !=
                   q::weight_sync_for_engine(cx.profile.method.weight_sync))
            e = BindingMismatch::WeightSync;
          require(e == status.field);
          return 0;
        } else if constexpr (std::same_as<T, Status::ReportTimeOutOfRange>) {
          require(r.created_at < 1 || r.created_at > max_timestamp);
          return 1;
        } else if constexpr (std::same_as<T, Status::ReportPredatesProfile>) {
          require(r.created_at < cx.profile.created_at);
          return 2;
        } else if constexpr (std::same_as<T, Status::ReportFromFuture>) {
          require(r.created_at > std::min(cx.issued + 30, max_timestamp));
          return 3;
        } else if constexpr (std::same_as<T, Status::GeometryExceedsHorizon>) {
          require(r.contract.warmup_steps + r.contract.window_steps >=
                  cx.profile.lifecycle.horizon_steps);
          return 4;
        } else if constexpr (std::same_as<T, Status::ReportNotPositive>) {
          require(!q::positive(r.verdict) && status.verdict == r.verdict &&
                  status.reason == r.reason);
          return 5;
        } else if constexpr (std::same_as<T, Status::ProfileContradiction>) {
          require(r.contract.bundle != q::Bundle::RescoreFusion ||
                  !packing(status.contradiction));
          return 6;
        } else if constexpr (std::same_as<T, Status::NumericsOutsidePolicy>) {
          require(numerical_mismatch(cx.req.policy(), r.contract.numerics) ==
                  status.mismatch);
          return 7;
        } else if constexpr (std::same_as<T, Status::TimingNotRequested> ||
                             std::same_as<T, Status::TimingOutOfRange> ||
                             std::same_as<T, Status::InsufficientTimingPairs>)
          return 8;
        else
          return 9;
      },
      s.status.value);
  if (stage >= 1) require(bound_profile(r, cx.profile));
  if (stage >= 2) require(r.created_at >= 1 && r.created_at <= max_timestamp);
  if (stage >= 3) require(r.created_at >= cx.profile.created_at);
  if (stage >= 4)
    require(r.created_at <= std::min(cx.issued + 30, max_timestamp));
  if (stage >= 5)
    require(r.contract.warmup_steps + r.contract.window_steps <
            cx.profile.lifecycle.horizon_steps);
  if (stage >= 6) require(q::positive(r.verdict));
  if (stage < 8) {
    no_observations(s);
    return;
  }
  require(!numerical_mismatch(cx.req.policy(), r.contract.numerics),
          Error::UnpermittedAdvice);
  require(s.numerical == NumericalScope{NumericalScope::FixedWorkRegion{
                             r.contract.numerics.method, r.verdict}});
  const auto& t = r.timing;
  PerformanceScope performance{PerformanceScope::NotAssessed{}};
  if (stage == 9) {
    require(t.status == q::TimingStatus::Measured);
    require(t.pairs >= cx.req.policy().min_timing_pairs,
            Error::UnpermittedAdvice);
    if (!t.median_pair_saving_ppm || !t.worst_pair_saving_ppm)
      throw Failure{Error::BindingMismatch};
    const auto worst = *t.worst_pair_saving_ppm;
    Status expected{Status::MeasuredRegionOnly{}};
    if (worst <= 0)
      expected = Status{Status::NoMeasuredRegionBenefit{}};
    else if (static_cast<std::uint64_t>(worst) <
             cx.req.policy().min_worst_pair_saving_ppm)
      expected = Status{Status::BelowCustomerSavingThreshold{}};
    require(s.status == expected, Error::UnpermittedAdvice);
    performance =
        PerformanceScope{PerformanceScope::FixedWorkRegionEmpiricalPaired{
            t.pairs, *t.median_pair_saving_ppm, worst}};
  } else {
    Status expected{};
    switch (t.status) {
      case q::TimingStatus::NotRequested:
        expected = Status{Status::TimingNotRequested{}};
        break;
      case q::TimingStatus::OutOfRange:
        expected = Status{Status::TimingOutOfRange{}};
        break;
      case q::TimingStatus::Measured:
        require(t.pairs < cx.req.policy().min_timing_pairs);
        expected = Status{Status::InsufficientTimingPairs{}};
        break;
      case q::TimingStatus::NotReportedVerdictNotPositive:
        throw Failure{Error::BindingMismatch};
    }
    require(s.status == expected);
  }
  require(s.performance == performance);
  std::vector<q::BoundTiming> timings;
  for (const auto& bytes : cx.req.timings()) {
    auto bound = bound_timing(cx.req, bytes, cx.reports);
    if (bound.first == index) timings.push_back(std::move(bound.second));
  }
  AbsoluteTiming expected{AbsoluteTiming::NotAssessed{}};
  require(timings.size() <= 1);
  if (timings.size() == 1) {
    if (is<Status::TimingNotRequested>(s.status))
      expected = AbsoluteTiming{
          AbsoluteTiming::Unavailable{UnavailableTiming::NotRequested}};
    else if (is<Status::TimingOutOfRange>(s.status))
      expected = AbsoluteTiming{
          AbsoluteTiming::Unavailable{UnavailableTiming::OutOfRange}};
    else if (stage == 9)
      expected = absolute(timings[0]);
  }
  require(s.absolute_timing == expected);
}
void check_slot(const Context& cx, const Slot& s, q::Bundle bundle,
                Permission permission, bool refused) {
  require(s.exact_over_reals ==
          (bundle == q::Bundle::RescoreFusion
               ? RuleClassification::DeclaredExactOverRealsNotCertified
               : RuleClassification::ExperimentalGuardedUnproved));
  if (refused) {
    require(is<Status::InputRefused>(s.status));
    no_observations(s);
    return;
  }
  require(!is<Status::InputRefused>(s.status), Error::InvalidArtifact);
  if (permission == Permission::NotPermitted) {
    require(is<Status::NotPermitted>(s.status), Error::UnpermittedAdvice);
    no_observations(s);
    return;
  }
  require(!is<Status::NotPermitted>(s.status), Error::UnpermittedAdvice);
  std::vector<std::size_t> matching;
  for (std::size_t i = 0; i < cx.reports.size(); ++i)
    if (cx.reports[i].contract.bundle == bundle) matching.push_back(i);
  if (matching.empty()) {
    require(is<Status::NoReport>(s.status));
    no_observations(s);
  } else if (matching.size() == 1)
    check_report(cx, s, matching[0], cx.reports[matching[0]]);
  else {
    require(is<Status::ConflictingReports>(s.status));
    no_observations(s);
  }
}
void accumulate(std::uint64_t& total, std::uint64_t value) {
  require(value <= std::numeric_limits<std::uint64_t>::max() - total,
          Error::InvalidArtifact);
  total += value;
}
CalibrationTally calibration(const p::ProfileSummary& p,
                             std::span<const q::Summary> reports,
                             std::uint64_t issued) {
  auto wall = p.lifecycle.child_wall_us;
  std::uint64_t builds = 1, steps = p.lifecycle.discarded_steps, count = 0;
  for (const auto& r : reports)
    if (bound_profile(r, p) && r.created_at >= 1 &&
        r.created_at <= max_timestamp && r.created_at >= p.created_at &&
        r.created_at <= std::min(issued + 30, max_timestamp)) {
      accumulate(wall, r.cost.run_wall_us);
      accumulate(builds, r.cost.factory_builds);
      accumulate(steps, r.cost.optimizer_steps);
      accumulate(count, 1);
    }
  return {Decimal(wall),
          Decimal(builds),
          Decimal(steps),
          count,
          CostCompleteness::VisibleReportsOnlyIncomplete,
          ProgressScope::DiscardedNotTrainingProgress,
          DeviceOccupancy::NotGpuTime};
}
void include_kind(KindTotals& total, const c::SessionExport& e,
                  c::RunKind kind) {
  const auto k = e.kind(kind);
  accumulate(total.succeeded, k.succeeded);
  accumulate(total.failed_before_launch_attempt,
             k.failed_before_launch_attempt);
  accumulate(total.failed_after_launch_attempt, k.failed_after_launch_attempt);
  accumulate(total.interrupted, k.interrupted);
  accumulate(total.timeout, k.timeout);
  accumulate(total.unknown_no_terminal, k.unknown_no_terminal);
  accumulate(total.host_wall_out_of_range, k.host_wall_out_of_range);
  accumulate(total.terminal, e.terminal(kind));
  accumulate(total.measured, e.measured(kind));
  if (k.measured_host_wall_us_sum) {
    auto sum = total.measured_host_wall_us_sum
                   ? total.measured_host_wall_us_sum->value()
                   : 0;
    accumulate(sum, *k.measured_host_wall_us_sum);
    total.measured_host_wall_us_sum = Decimal(sum);
  }
}
Sessions sessions(const Request& req) {
  const auto& raw = req.session_exports();
  if (raw.empty()) return Sessions{Sessions::NoExports{}};
  std::vector<c::SessionExport> parsed;
  parsed.reserve(raw.size());
  for (const auto& b : raw)
    parsed.push_back(checked(c::SessionExport::parse(b)));
  std::vector<std::size_t> unique;
  for (std::size_t i = 0; i < parsed.size(); ++i) {
    std::optional<std::size_t> prev;
    for (std::size_t j = 0; j < i; ++j)
      if (parsed[j].session_id() == parsed[i].session_id()) {
        prev = j;
        break;
      }
    if (prev) {
      if (raw[i] != raw[*prev])
        return Sessions{Sessions::Refused{SessionRefusal::SessionIdConflict}};
    } else
      unique.push_back(i);
  }
  KindTotals profile{}, qualify{};
  std::uint64_t unknown = 0, damaged = 0, reserved = 0;
  for (auto i : unique) {
    const auto& e = parsed[i];
    include_kind(profile, e, c::RunKind::ProfileRun);
    include_kind(qualify, e, c::RunKind::QualifyRun);
    accumulate(unknown, e.unknown_reservation_missing());
    accumulate(damaged, e.damaged());
    accumulate(reserved, e.reserved());
  }
  auto coverage = damaged > 0 ? c::Coverage::DamagedPresent
                  : (unknown > 0 || profile.unknown_no_terminal > 0 ||
                     qualify.unknown_no_terminal > 0)
                      ? c::Coverage::UnknownPresent
                      : c::Coverage::AllRegisteredTerminal;
  return Sessions{Sessions::Accepted{
      static_cast<std::uint64_t>(raw.size()),
      static_cast<std::uint64_t>(unique.size()),
      static_cast<std::uint64_t>(raw.size() - unique.size()),
      profile,
      qualify,
      unknown,
      damaged,
      reserved,
      coverage,
      {SessionAttestation::SelfReportedUnauthenticated,
       SessionIdentity::DeclaredNonceNotDistinctWork,
       Deduplication::ExactBytesWithinOneCallOnly,
       SessionBinding::UnboundNoWorkloadProfileHardwareOrTime,
       HostWall::CumulativeLowerBoundMeasuredTerminalsOnly,
       SessionCompleteness::ExcludedAndUnknownCostsUnbounded,
       NotRecorded::NotRecorded, NotRecorded::NotRecorded}}};
}
}  // namespace akavion::protocol::assessment_check_detail
namespace akavion::protocol::assessment {
std::expected<Advice, Error> check_response(std::string_view request_bytes,
                                            std::string_view response_bytes,
                                            std::uint64_t now) {
  namespace d = assessment_check_detail;
  namespace codec = assessment_response_detail;
  try {
    auto req = d::checked(Request::parse(request_bytes, now));
    d::require(
        !response_bytes.empty() && response_bytes.size() <= max_response_bytes,
        Error::InvalidArtifact);
    Response r{};
    std::optional<measurement::Measurement> m;
    if (req.schema() == RequestSchema::V1) {
      r = d::checked(codec::decode<Response>(response_bytes));
      d::require(r.schema == ResponseSchema::V1, Error::InvalidArtifact);
      d::require(d::checked(r.to_bytes()) == response_bytes,
                 Error::InvalidArtifact);
    } else if (req.schema() == RequestSchema::V3)
      return std::unexpected(Error::InvalidArtifact);
    else {
      auto v = d::checked(codec::decode<ResponseV2>(response_bytes));
      d::require(v.schema == ResponseSchema::V2, Error::InvalidArtifact);
      d::require(d::checked(v.to_bytes()) == response_bytes,
                 Error::InvalidArtifact);
      r = {v.schema,
           std::move(v.request_id),
           std::move(v.request_sha256),
           v.issued_at,
           v.expires_at,
           v.evidence,
           v.authority,
           v.contract,
           v.decision,
           v.input,
           v.candidates,
           v.calibration,
           v.sessions};
      m = v.measurement;
    }
    auto digest = crypto::sha256(
        std::span{reinterpret_cast<const std::uint8_t*>(request_bytes.data()),
                  request_bytes.size()});
    d::require(digest.has_value(), Error::InvalidArtifact);
    auto hash = crypto::lower_hex(*digest);
    d::require(hash.has_value(), Error::InvalidArtifact);
    d::require(r.request_id == req.request_id() && r.request_sha256 == *hash);
    // Request::parse has already bounded now and created_at, avoiding unsigned
    // overflow.
    d::require(r.issued_at >= 1 && r.issued_at <= d::max_timestamp &&
                   r.issued_at >= d::sat_sub(req.created_at(), 30) &&
                   r.issued_at <= now + 30 && r.expires_at > r.issued_at &&
                   r.expires_at <= r.issued_at + 120 &&
                   r.expires_at <= req.created_at() + 300 && now < r.expires_at,
               Error::StaleArtifact);
    auto profile = d::checked(profile::ProfileSummary::parse(req.profile()));
    std::vector<qualification::Summary> reports;
    for (const auto& b : req.reports())
      reports.push_back(d::checked(qualification::Summary::parse(b)));
    const auto refused = d::global_refusal(req, profile, reports, r.issued_at);
    if (refused)
      d::require(r.input == InputStatus{InputStatus::Refused{*refused}});
    else
      d::require(d::is<InputStatus::Accepted>(r.input));
    const std::array slots{&r.candidates.rescore_fusion,
                           &r.candidates.row_packing, &r.candidates.composed};
    const auto& policy = req.policy();
    const std::array permissions{policy.rescore_fusion, policy.row_packing,
                                 policy.composed};
    const std::array bundles{qualification::Bundle::RescoreFusion,
                             qualification::Bundle::RowPacking,
                             qualification::Bundle::Composed};
    for (std::size_t i = 0; i < slots.size(); ++i)
      d::check_slot({req, profile, reports, r.issued_at}, *slots[i], bundles[i],
                    permissions[i], refused.has_value());
    auto reason = BaselineReason::NoEligibleCandidate;
    if (refused)
      reason = BaselineReason::InputRefused;
    else if (std::ranges::all_of(permissions, [](auto p) {
               return p == Permission::NotPermitted;
             }))
      reason = BaselineReason::NoCandidatePermitted;
    else if (std::ranges::any_of(slots, [](auto s) {
               return d::is<Status::MeasuredRegionOnly>(s->status);
             }))
      reason = BaselineReason::BreakEvenEvidenceUnavailable;
    d::require(r.decision == Decision{Decision::Baseline{reason}},
               Error::InvalidArtifact);
    std::optional<CalibrationTally> tally;
    if (!refused) tally = d::calibration(profile, reports, r.issued_at);
    d::require(r.calibration == tally);
    d::require(r.sessions == d::sessions(req));
    if (req.measurement() && m) {
      auto result = measurement::check(*req.measurement(), *m, reports,
                                       refused.has_value());
      if (!result) return std::unexpected(result.error());
    } else
      d::require(!req.measurement() && !m);
    return Advice(std::move(r), m);
  } catch (const d::Failure& f) {
    return std::unexpected(f.error);
  }
}
}  // namespace akavion::protocol::assessment
