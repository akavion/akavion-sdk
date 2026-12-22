#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/historical_run.h"
namespace akavion::protocol::historical_test {
inline void require(bool value) {
  if (!value) throw std::runtime_error("historical_run_test_failure");
}
inline std::string load(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("fixture_unavailable");
  return {std::istreambuf_iterator<char>(input), {}};
}
inline std::string digest(std::string_view bytes) {
  const auto d = crypto::sha256(std::span{
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  require(d.has_value());
  auto s = crypto::lower_hex(*d);
  require(s.has_value());
  return std::move(*s);
}
struct Fixture {
  std::string request, response, baseline;
};
inline Fixture synthetic(const std::string& root) {
  constexpr std::uint64_t now = 1800000000;
  auto old = assessment::Request::parse(
      load(root + "/cpp/tests/fixtures/planning-service/"
                  "assessment-request.synthetic.v1.json"),
      now);
  require(old.has_value());
  auto p = profile::ProfileSummary::parse(old->profile());
  require(p.has_value());
  p->stack.runtime = profile::Runtime::V060;
  p->created_at = now - 20;
  p->stack.vllm = profile::VllmVersion::V0230;
  p->timing.phases.weight_sync.coverage =
      profile::Coverage::InstrumentedNotInvoked;
  p->method.beta_zero = true;
  p->method.use_vllm = true;
  p->method.vllm_mode = profile::VllmMode::Colocate;
  p->method.is_correction = true;
  p->method.is_mode = profile::IsMode::TokenTruncate;
  p->observed.rescore_fusion_blockers.no_engine_mismatch_correction = false;
  p->lifecycle.horizon_steps = 10000;
  auto pb = profile::serialize_value(*p);
  require(pb.has_value());
  auto q = qualification::Summary::parse(
      load(root + "/cpp/tests/fixtures/cli/"
                  "qualification-summary.pre-m2a.synthetic.v1.json"));
  require(q.has_value());
  q->stack = p->stack;
  q->device = p->device;
  q->profile_id = p->profile_id;
  q->created_at = now - 15;
  auto qb = qualification::serialize_value(*q);
  require(qb.has_value());
  run::Live l{run::LiveSchema::V1,
              std::string(32, '2'),
              digest(*pb),
              digest(*qb),
              now - 10,
              run::Source::RuntimeObservation,
              run::LiveScope::ActualGenerationRewardsAndRuntimeFusionHookPrefix,
              run::Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome,
              profile::Attestation::SelfReported,
              profile::Runtime::V060,
              1,
              2,
              10000,
              1000,
              true,
              {}};
  for (std::size_t i = 0; i < 3; ++i)
    l.pairs.push_back({i % 2 == 0 ? qualification::PairOrder::BaselineFirst
                                  : qualification::PairOrder::CandidateFirst,
                       10000000, 5000000, 1000, 1000, true, true, 3, 6, 0});
  auto lb = l.to_bytes();
  require(lb.has_value());
  run::Costs c{std::string(32, '3'),
               run::CostScope::RegisteredCampaign,
               l.profile_sha256,
               l.report_sha256,
               digest(*lb),
               now - 30,
               now - 5,
               1000000,
               1000,
               1000000,
               true};
  run::Intent intent{
      run::Start::FreshOnlyNoResume,
      run::ForecastMode::ConditionalEmpiricalLivePrefixAcknowledged, l, c};
  auto policy = old->policy();
  policy.numerics.deterministic_replay = assessment::Permission::Permitted;
  policy.numerics.max_floor_factor_milli = 10000;
  policy.numerics.max_allowance_ppb = 100000000;
  const std::array reports{std::string_view(*qb)};
  auto raw = assessment::Request::create_run(
      {std::string(32, '1'), now}, policy, intent, {*pb, reports, {}, {}}, now);
  require(raw.has_value());
  auto req = assessment::Request::parse(*raw, now);
  require(req.has_value());
  auto forecast = run::fusion_prerequisites(*req, now);
  require(forecast.has_value());
  run::Response response{
      run::RunSchema::V3,
      std::string(req->request_id()),
      digest(*raw),
      now,
      now + 120,
      run::Strategy::RescoreFusion,
      run::Reason::ConditionalEmpiricalForecast,
      run::Assurance::OrdinaryLocalGuards,
      run::Semantics::BaselineOrAlignedRescore,
      run::Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome,
      *forecast};
  auto bytes = response.to_bytes();
  require(bytes.has_value());
  response.strategy = run::Strategy::Baseline;
  response.reason = run::Reason::PrivateConservativePolicy;
  response.forecast.reset();
  auto baseline = response.to_bytes();
  require(baseline.has_value());
  return {std::move(*raw), std::move(*bytes), std::move(*baseline)};
}
}  // namespace akavion::protocol::historical_test
