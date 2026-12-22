#include "akavion/protocol/run_v4_request.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <type_traits>

#include "run_v4_request_fixture.h"

// Test-only replacement allocation functions exercise copy assignment's strong
// exception guarantee. The budget is enabled only around that assignment.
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
    std::cerr << "m2f2_request_test_failure\n";
    std::exit(1);
  }
}
}  // namespace
int main() {
  try {
    static_assert(!std::is_default_constructible_v<run_v4::RequestV4>);
    static_assert(!std::is_aggregate_v<run_v4::RequestV4>);
    auto intent = run_v4::IntentV2::parse(m2f2_test::empty_intent);
    auto config = strategy::StrategyConfigV3::parse(m2f2_test::baseline_config);
    check(intent && config);
    auto input = std::string(m2f2_test::configuration);
    auto bytes = run_v4::RequestV4::create(
        {"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1800000000}, *config, *intent,
        {input, {}, {}, {}}, 1800000000);
    check(bool(bytes));
    auto request = run_v4::RequestV4::parse(*bytes, 1800000000);
    input.clear();
    input.shrink_to_fit();
    bytes->clear();
    bytes->shrink_to_fit();
    check(bool(request));
    auto copy = *request;
    request = std::unexpected(Error::InvalidArtifact);
    auto moved = std::move(copy);
    auto canonical = moved.to_bytes();
    check(canonical && moved.profile() == m2f2_test::configuration &&
          moved.reports().empty() && moved.created_at() == 1800000000 &&
          moved.request_id() == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" &&
          moved.policy() == config->policy && moved.intent() == *intent &&
          moved.config_sha256() == *config->sha256());
    check(*moved.semantics(strategy::Composition::Baseline) ==
          strategy::SemanticsV3::BaselineCustomerMethod);
    check(*moved.semantics(strategy::Composition::ComposedExact) ==
          strategy::SemanticsV3::DirectComposedExact);
    const auto larger_profile =
        std::string(m2f2_test::configuration) + std::string(512, ' ');
    const auto source_bytes = run_v4::RequestV4::create(
        {"cccccccccccccccccccccccccccccccc", 1800000000}, *config, *intent,
        {larger_profile, {}, {}, {}}, 1800000000);
    check(bool(source_bytes));
    const auto source = run_v4::RequestV4::parse(*source_bytes, 1800000000);
    check(bool(source));
    bool copied = false;
    std::size_t failures = 0;
    for (std::size_t budget = 0; budget != 64; ++budget) {
      auto destination = moved;
      const auto snapshot = destination;
      allocation_failure::remaining = budget;
      try {
        destination = *source;
      } catch (const std::bad_alloc&) {
        allocation_failure::remaining.reset();
        ++failures;
        check(destination == snapshot);
        continue;
      }
      allocation_failure::remaining.reset();
      check(destination == *source);
      copied = true;
      break;
    }
    check(copied && failures > 0);
    for (const auto now : {1799999970ULL, 1800000000ULL, 1800000299ULL})
      check(bool(run_v4::RequestV4::parse(*canonical, now)));
    for (const auto now : {1799999969ULL, 1800000300ULL}) {
      const auto stale = run_v4::RequestV4::parse(*canonical, now);
      check(!stale && stale.error() == Error::StaleArtifact);
    }
    for (const auto now : {0ULL, 4102444801ULL,
                           std::numeric_limits<unsigned long long>::max()}) {
      const auto invalid = run_v4::RequestV4::parse(*canonical, now);
      check(!invalid && invalid.error() == Error::InvalidArtifact);
    }
    check(!run_v4::RequestV4::parse(*canonical + " ", 1800000000));
    auto live = run_v4::IntentV2::parse(m2f2_test::live_intent);
    if (!live || !live->live_coverage.has_value()) return 1;
    live->live_coverage->complete = false;
    live->live_coverage->counters.complete = false;
    live->live_coverage->counters.nonfinite_state = true;
    check(bool(
        live->validate()));  // Truthful negative evidence is intrinsic input.
    live->costs = run::Costs{};
    check(!live->validate() && bool(run_v4::serialize_value(*live)));
    auto historical =
        run_v4::RequestV4::parse(m2f2_test::historical_request, 1800000000);
    check(historical &&
          *historical->semantics(strategy::Composition::ComposedExact) ==
              strategy::SemanticsV3::ComposedExact);
    auto composed =
        strategy::StrategyConfigV3::parse(m2f2_test::composed_config);
    check(bool(composed));
    // Intent forecast disagreement is constructible; config binding is later.
    const auto disagreement = run_v4::RequestV4::create(
        {"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", 1800000000}, *composed, *intent,
        {m2f2_test::configuration, {}, {}, {}}, 1800000000);
    check(bool(disagreement));
    const std::array<std::string_view, 2> reports{"{}", "{}"};
    check(!run_v4::RequestV4::create(
        {"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1800000000}, *config, *intent,
        {m2f2_test::configuration, reports, {}, {}}, 1800000000));
    std::cout << "m2f2_request_test_ok\n";
    return 0;
  } catch (...) {
    std::cerr << "m2f2_request_test_exception\n";
    return 1;
  }
}
