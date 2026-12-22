#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <optional>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/qualification.h"
#include "akavion/protocol/run_v4_prerequisites.h"
#include "run_v4_request_fixture.h"

// Test-only allocator fault injection; inactive outside the evaluated call.
namespace allocation_failure {
thread_local std::optional<std::size_t> remaining;
}
void* operator new(std::size_t size) {
  if (allocation_failure::remaining) {
    if (*allocation_failure::remaining == 0) throw std::bad_alloc{};
    --*allocation_failure::remaining;
  }
  if (void* memory = std::malloc(size == 0 ? 1 : size)) return memory;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace {
using namespace akavion::protocol;
void check(bool condition) {
  if (!condition) {
    std::cerr << "m2f3_prerequisite_test_failure\n";
    std::exit(1);
  }
}
run_v4::RequestV4 request(const strategy::StrategyConfigV3& config,
                          const run_v4::ConfigurationV1& snapshot,
                          run_v4::IntentV2 intent) {
  const auto profile = run_v4::serialize_value(snapshot);
  check(bool(profile));
  const auto encoded = run_v4::RequestV4::create(
      {"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1800000000}, config,
      std::move(intent), {*profile, {}, {}, {}}, 1800000000);
  check(bool(encoded));
  const auto parsed = run_v4::RequestV4::parse(*encoded, 1800000000);
  check(bool(parsed));
  return *parsed;
}
void reason(const run_v4::RequestV4& req, run_v4::ReasonV4 expected) {
  const auto result = run_v4::composed_prerequisites(req, 1800000000);
  check(!result && result.error() == expected);
}
template <typename Operation, typename Verify>
std::size_t allocation_faults(Operation operation, Verify verify) {
  bool completed = false;
  std::size_t native_failures = 0;
  for (std::size_t budget = 0; budget != 4096; ++budget) {
    allocation_failure::remaining = budget;
    try {
      const auto result = operation();
      allocation_failure::remaining.reset();
      if (verify(result)) {
        completed = true;
        break;
      }
    } catch (const std::bad_alloc&) {
      allocation_failure::remaining.reset();
    } catch (const run_v4::PrerequisiteEvaluationFailure&) {
      allocation_failure::remaining.reset();
      ++native_failures;
    }
  }
  check(completed);
  return native_failures;
}
}  // namespace
int main() {
  try {
    using R = run_v4::ReasonV4;
    constexpr std::array reasons{R::CustomerBaseline,
                                 R::ConfigurationMismatch,
                                 R::NumericalNotWithinBound,
                                 R::QualificationMissing,
                                 R::LiveCoverageMissing,
                                 R::LiveCoverageNotAdmissible,
                                 R::ForecastNotAcknowledged,
                                 R::PrivateConservativePolicy,
                                 R::CustomerRequestedNoBenefitForecast};
    for (const auto r : reasons) {
      const auto text = run_v4::serialize_value(r);
      check(text && *text == "\"" + std::string(run_v4::label(r)) + "\"");
      const auto decoded = run_v4::decode_reason_scalar<R>(*text);
      check(decoded && *decoded == r &&
            *run_v4::reason_from_label(run_v4::label(r)) == r);
    }
    // Deliberately forge a value to check the native-only refusal boundary.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto forged = static_cast<R>(255);
    check(run_v4::label(forged).empty());
    check(!run_v4::serialize_value(forged));
    check(!run_v4::reason_from_label("QualificationMissing"));
    check(!run_v4::decode_reason_scalar<R>("{}"));
    auto baseline =
        strategy::StrategyConfigV3::parse(m2f2_test::baseline_config);
    auto composed =
        strategy::StrategyConfigV3::parse(m2f2_test::composed_config);
    auto snapshot = run_v4::configuration(m2f2_test::configuration);
    auto intent = run_v4::IntentV2::parse(m2f2_test::empty_intent);
    check(baseline && composed && snapshot && intent);
    baseline->capabilities = {true, true, false, 0, 0};
    auto cpu = request(*baseline, *snapshot, *intent);
    reason(cpu,
           R::CustomerBaseline);  // Baseline precedes forecast/config support.
    check(bool(baseline->check_request(cpu)));
    auto invalid = *baseline;
    invalid.methods.push_back(strategy::MethodV3::RescoreFusion);
    const auto bad_config = invalid.check_request(cpu);
    check(!bad_config && bad_config.error() == Error::InvalidArtifact);
    auto unsupported = request(*composed, *snapshot, *intent);
    reason(unsupported,
           R::ForecastNotAcknowledged);  // Forecast precedes support.
    const auto mismatch = composed->check_request(unsupported);
    check(!mismatch && mismatch.error() == Error::BindingMismatch);
    intent->forecast = run_v4::ForecastModeV4::
        CustomerRequestedCompositionNoBenefitForecastAcknowledged;
    unsupported = request(*composed, *snapshot, *intent);
    reason(unsupported, R::LiveCoverageNotAdmissible);
    auto gpu = *snapshot;
    gpu.device.kind = profile::DeviceKind::Cuda;
    gpu.device.cuda_model = profile::CudaModel::H100Sxm580gb;
    gpu.device.visible_devices = 1;
    gpu.stack.vllm = profile::VllmVersion::V0230;
    gpu.method.use_vllm = true;
    gpu.method.vllm_mode = profile::VllmMode::Colocate;
    gpu.method.beta_zero = true;
    gpu.method.is_correction = true;
    gpu.method.is_mode = profile::IsMode::TokenMask;
    gpu.method.loss_type = profile::LossType::DrGrpo;
    gpu.observed.rescore_fusion_blockers.no_engine_mismatch_correction = false;
    const auto direct = request(*composed, gpu, *intent);
    check(direct.reports().empty() && !direct.intent().live_coverage);
    for (auto now : {std::uint64_t{0}, std::uint64_t{1800000000},
                     std::numeric_limits<std::uint64_t>::max()})
      check(bool(run_v4::composed_prerequisites(direct, now)));
    check(bool(composed->check_request(direct)));
    auto no_evidence = *composed;
    no_evidence.required_evidence.clear();
    check(bool(no_evidence.check_request(request(no_evidence, gpu, *intent))));
    for (const auto mode :
         {profile::IsMode::TokenMask, profile::IsMode::TokenTruncate,
          profile::IsMode::SequenceMask, profile::IsMode::SequenceTruncate}) {
      auto p = gpu;
      p.method.is_mode = mode;
      check(bool(
          run_v4::composed_prerequisites(request(*composed, p, *intent), 0)));
    }
    // A non-capability unsupported fact gives a Baseline reason but the bound
    // registry request remains valid. check_request is not composition
    // selection.
    auto no_beta = gpu;
    no_beta.method.beta_zero = false;
    auto req = request(*composed, no_beta, *intent);
    reason(req, R::LiveCoverageNotAdmissible);
    check(bool(composed->check_request(req)));
    // Capabilities are compared after exact digest/policy/forecast binding.
    for (auto memory : {std::uint16_t{24}, std::uint16_t{40}}) {
      auto c = *composed;
      c.capabilities.memory_gib_per_gpu = memory;
      req = request(c, gpu, *intent);
      auto bound = c.check_request(req);
      check(!bound && bound.error() == Error::BindingMismatch);
    }
    auto historical =
        run_v4::RequestV4::parse(m2f2_test::historical_request, 1800000000);
    check(historical && bool(run_v4::composed_prerequisites(*historical, 0)) &&
          bool(composed->check_request(*historical)));
    // This matching request includes both optional report and live evidence.
    // Failure at any C++ allocation must never invent a configuration mismatch.
    check(historical->intent().live_coverage.has_value());
    const auto native_failures = allocation_faults(
        [&] { return run_v4::composed_prerequisites(*historical, 0); },
        [](const auto& result) {
          check(bool(result));
          return true;
        });
    check(native_failures > 0);
    // Binding translates the separate native hash failure to InvalidArtifact,
    // while general parser/container bad_alloc remains a caller exception.
    const auto uncontained_failures = allocation_faults(
        [&] { return composed->check_request(*historical); },
        [](const auto& result) {
          check(result || result.error() == Error::InvalidArtifact);
          return bool(result);
        });
    check(uncontained_failures == 0);
    // The same infrastructure failure must not become an acceptable Baseline
    // reason in the next admission layer. Ordinary CustomerBaseline stays
    // valid.
    auto live_baseline = *baseline;
    live_baseline.capabilities = composed->capabilities;
    check(!historical->reports().empty());
    const std::array<std::string_view, 1> live_reports{
        historical->reports().front()};
    const auto baseline_bytes = run_v4::RequestV4::create(
        {"cccccccccccccccccccccccccccccccc", 1800000000}, live_baseline,
        historical->intent(), {historical->profile(), live_reports, {}, {}},
        1800000000);
    check(bool(baseline_bytes));
    const auto baseline_live =
        run_v4::RequestV4::parse(*baseline_bytes, 1800000000);
    check(bool(baseline_live));
    const auto baseline_failures = allocation_faults(
        [&] { return run_v4::composed_prerequisites(*baseline_live, 0); },
        [](const auto& result) {
          check(!result &&
                result.error() == run_v4::ReasonV4::CustomerBaseline);
          return true;
        });
    check(baseline_failures > 0);
    // Keep exact optional evidence bytes and update their declared hash only
    // where appropriate. Negative numerical verdict is not an admission gate.
    auto report = qualification::Summary::parse(historical->reports().front());
    check(bool(report));
    report->verdict = qualification::Verdict::OutOfDeclaredBound;
    report->reason = qualification::Reason::ExceedsDeclaredBound;
    report->timing.status =
        qualification::TimingStatus::NotReportedVerdictNotPositive;
    report->timing.median_pair_saving_ppm.reset();
    report->timing.worst_pair_saving_ppm.reset();
    auto report_bytes = qualification::serialize_value(*report);
    check(bool(report_bytes));
    auto historical_intent = historical->intent();
    historical_intent.live_coverage.reset();
    const std::array<std::string_view, 1> report_views{*report_bytes};
    auto bytes = run_v4::RequestV4::create(
        {"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", 1800000000}, *composed,
        historical_intent, {historical->profile(), report_views, {}, {}},
        1800000000);
    check(bool(bytes));
    auto negative = run_v4::RequestV4::parse(*bytes, 1800000000);
    check(negative && bool(run_v4::composed_prerequisites(*negative, 0)) &&
          bool(composed->check_request(*negative)));
    report->profile_id = std::string(32, '0');
    report_bytes = qualification::serialize_value(*report);
    check(bool(report_bytes));
    const std::array<std::string_view, 1> mismatched_views{*report_bytes};
    bytes = run_v4::RequestV4::create(
        {"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", 1800000000}, *composed,
        historical_intent, {historical->profile(), mismatched_views, {}, {}},
        1800000000);
    check(bool(bytes));
    negative = run_v4::RequestV4::parse(*bytes, 1800000000);
    check(bool(negative));
    reason(*negative, R::ConfigurationMismatch);
    const auto binding = composed->check_request(*negative);
    check(!binding && binding.error() == Error::BindingMismatch);
    std::cout << "m2f3_prerequisite_test_ok\n";
    return 0;
  } catch (...) {
    std::cerr << "m2f3_prerequisite_test_exception\n";
    return 1;
  }
}
