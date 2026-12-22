#include "akavion/protocol/historical_run.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <type_traits>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/execution_readers.h"
namespace p = akavion::protocol;
namespace r = p::run;
namespace a = p::assessment;
void require(bool b) {
  if (!b) throw std::runtime_error("historical_run_test_failure");
}
std::string load(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("fixture_unavailable");
  return {std::istreambuf_iterator<char>(f), {}};
}
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const auto golden = load(argv[1]);
    constexpr std::uint64_t now = 1800000000;
    auto original = a::Request::parse(golden, now);
    require(original.has_value());
    std::vector<std::string_view> reports, timings, exports;
    for (const auto& s : original->reports()) reports.push_back(s);
    for (const auto& s : original->timings()) timings.push_back(s);
    for (const auto& s : original->session_exports()) exports.push_back(s);
    a::Artifacts artifacts{original->profile(), reports, timings, exports};
    auto copied = *original;
    require(copied == *original);
    auto moved = std::move(copied);
    copied = *original;
    moved = std::move(copied);
    require(moved == *original);
    auto v1 =
        a::Request::create({original->request_id(), original->created_at()},
                           original->policy(), artifacts, now);
    require(v1 && *v1 == golden);
    r::Intent intent{r::Start::FreshOnlyNoResume, r::ForecastMode::None,
                     std::nullopt, std::nullopt};
    auto raw =
        a::Request::create_run({original->request_id(), now},
                               original->policy(), intent, artifacts, now);
    require(raw.has_value());
    auto req = a::Request::parse(*raw, now);
    require(req && req->schema() == a::RequestSchema::V3 &&
            req->profile() == original->profile());
    auto f = r::fusion_prerequisites(*req, now);
    require(!f);
    auto digest = p::crypto::sha256(std::span{
        reinterpret_cast<const std::uint8_t*>(raw->data()), raw->size()});
    require(digest.has_value());
    auto hash = p::crypto::lower_hex(*digest);
    require(hash.has_value());
    r::Response response{
        r::RunSchema::V3,
        std::string(req->request_id()),
        *hash,
        now,
        now + 120,
        r::Strategy::Baseline,
        f.error(),
        r::Assurance::OrdinaryLocalGuards,
        r::Semantics::BaselineOrAlignedRescore,
        r::Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome,
        std::nullopt};
    auto bytes = response.to_bytes();
    require(bytes.has_value());
    auto plan = r::check_response(*raw, *bytes, now);
    require(plan.has_value());
    auto audit = plan->audit();
    auto audit_bytes = r::serialize_value(audit);
    require(audit_bytes &&
            audit_bytes->find("ordinary_rust_python_os_checks") !=
                std::string::npos);
    auto plan_moved = std::move(*plan);
    require(plan_moved.response() == response);
    require(audit.applied == response);
    require(!r::check_response(*raw, *bytes, now + 120));
    response.request_sha256 = std::string(64, 'f');
    bytes = response.to_bytes();
    auto bad = r::check_response(*raw, *bytes, now);
    require(!bad && bad.error() == p::Error::BindingMismatch);
    require(!a::Request::parse(" " + golden, now));
    auto stale = a::Request::parse(golden, now + 300);
    require(!stale && stale.error() == p::Error::StaleArtifact);
    a::measurement::Envelope envelope{
        a::measurement::Scope::OneBundleFixedWorkQualificationOnly,
        a::Permission::Permitted,
        a::Permission::NotPermitted,
        a::Permission::NotPermitted,
        {p::qualification::Method::Bitwise, std::nullopt, std::nullopt},
        1,
        2,
        3,
        false};
    require(envelope.validate(original->policy()).has_value());
    auto c = a::measurement::contract(
        envelope, a::measurement::Bundle::RescoreFusion,
        {1ULL << 20, p::qualification::FactoryReexecution::Acknowledged});
    require(c.has_value());
    auto work = a::measurement::planned_work(*c);
    require(work && work->planned_workers == 13 &&
            work->planned_optimizer_steps == 39);
    auto v2 = a::Request::create_measured({original->request_id(), now},
                                          original->policy(), envelope,
                                          artifacts, now);
    require(v2.has_value());
    auto measured = a::Request::parse(*v2, now);
    require(measured && measured->measurement());
    require(!envelope.validate_horizon(3));
    require(envelope.validate_horizon(4).has_value());
    static_assert(!std::is_default_constructible_v<r::CheckedRunPlan>);
    static_assert(!std::is_copy_constructible_v<r::CheckedRunPlan>);
    static_assert(!std::is_default_constructible_v<a::Request>);
    std::cout << "historical_run_tests_ok\n";
  } catch (...) {
    std::cerr << "historical_run_tests_failure\n";
    return 2;
  }
}
