#include "akavion/protocol/run_v4_admission.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace p = akavion::protocol;
namespace v = p::run_v4;
// Test-only allocation faults; never enabled outside the evaluated API call.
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
static_assert(!std::is_default_constructible_v<v::CheckedRunPlanV4>);
static_assert(!std::is_aggregate_v<v::CheckedRunPlanV4>);
static_assert(!std::is_copy_constructible_v<v::CheckedRunPlanV4>);
static_assert(!std::is_copy_assignable_v<v::CheckedRunPlanV4>);
static_assert(std::is_nothrow_move_constructible_v<v::CheckedRunPlanV4>);
static_assert(std::is_nothrow_move_assignable_v<v::CheckedRunPlanV4>);
static_assert(
    !std::is_constructible_v<v::CheckedRunPlanV4, v::ResponseV4, v::RequestV4>);
static_assert(
    std::same_as<decltype(std::declval<v::CheckedRunPlanV4&>().response()),
                 const v::ResponseV4&>);
static_assert(
    std::same_as<decltype(std::declval<v::CheckedRunPlanV4&>().request()),
                 const v::RequestV4&>);

void require(bool condition) {
  if (!condition) throw std::runtime_error("m2f4_test_failure");
}
std::string read(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("m2f4_fixture_unavailable");
  return {std::istreambuf_iterator<char>{input},
          std::istreambuf_iterator<char>{}};
}
// Mirrors the public checker for the fault-injection call.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void allocation_faults(std::string_view request, std::string_view response) {
  bool completed = false;
  std::size_t native_refusals = 0, uncontained_prerequisite_failures = 0;
  for (std::size_t budget = 0; budget != 8192; ++budget) {
    allocation_failure::remaining = budget;
    try {
      const auto result =
          v::check_admitted_v4(request, response, 1800000000ULL);
      allocation_failure::remaining.reset();
      require(result || result.error() == p::Error::InvalidArtifact);
      if (result) {
        completed = true;
        break;
      }
      ++native_refusals;
    } catch (const std::bad_alloc&) {
      allocation_failure::remaining.reset();
    } catch (const v::PrerequisiteEvaluationFailure&) {
      allocation_failure::remaining.reset();
      ++uncontained_prerequisite_failures;
    }
  }
  require(completed && native_refusals > 0 &&
          uncontained_prerequisite_failures == 0);
}
template <typename Operation, typename Verify>
void accessor_faults(Operation operation, Verify verify) {
  bool completed = false;
  std::size_t refusals = 0;
  for (std::size_t budget = 0; budget != 8192; ++budget) {
    allocation_failure::remaining = budget;
    try {
      const auto result = operation();
      allocation_failure::remaining.reset();
      require(result || result.error() == p::Error::InvalidArtifact);
      if (result) {
        verify(*result);
        completed = true;
        break;
      }
      ++refusals;
    } catch (const std::bad_alloc&) {
      allocation_failure::remaining.reset();
    }
  }
  require(completed && refusals > 0);
}
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const std::string root = argv[1];
    const auto response =
        read(root + "/run-response.composed.synthetic.v4.json");
    require(v::admission_from_label<v::RunSchemaV4>(
                "akavion.run-response.v4") == v::RunSchemaV4::V4);
    require(v::admission_from_label<v::BenefitV4>("not_forecast") ==
            v::BenefitV4::NotForecast);
    require(v::admission_from_label<p::run::Assurance>(
                p::run::label(p::run::Assurance::OrdinaryLocalGuards)) ==
            p::run::Assurance::OrdinaryLocalGuards);
    require(
        !v::admission_from_label<v::RunSchemaV4>("akavion.run-response.v3"));
    require(!v::admission_from_label<v::BenefitV4>("Not_Forecast"));
    require(!v::admission_from_label<p::run::Assurance>("ordinary"));
    auto value = v::decode_response(response);
    require(value.has_value());
    require(value->to_bytes() ==
            std::expected<std::string, p::Error>{response});
    // DTO writing is deliberately unvalidated; all u64 values survive.
    value->request_id = "not a nonce\n\t\r\b\f\"\\\x7f\xc3\xa9";
    value->request_sha256 = std::string("\0bad-hash", 9);
    value->issued_at = std::numeric_limits<std::uint64_t>::max();
    value->expires_at = 0;
    value->activation_upper_us = std::numeric_limits<std::uint64_t>::max();
    const auto raw = v::serialize_value(*value), bytes = value->to_bytes();
    require(raw && bytes && *bytes == *raw + "\n");
    require(v::decode_response(*raw) == value);
    for (const auto n : {std::uint64_t{0}, std::uint64_t{1},
                         std::numeric_limits<std::uint64_t>::max()}) {
      value->issued_at = n;
      value->expires_at = n;
      value->activation_upper_us = n;
      const auto encoded = v::serialize_value(*value);
      require(encoded && v::decode_response(*encoded) == value);
    }
    value->request_id = std::string(1, static_cast<char>(0xff));
    require(!value->to_bytes() && !v::serialize_value(*value));
    value = v::decode_response(response);
    require(value.has_value());
    // Every forged enum field must be refused; no fabricated string is emitted.
    const auto original = *value;
    const auto forged = [&](auto member) {
      auto copy = original;
      using T = std::remove_cvref_t<decltype(copy.*member)>;
      // Deliberately test a value that Rust's closed enum cannot represent.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      copy.*member = static_cast<T>(255);
      require(!copy.to_bytes() && !v::serialize_value(copy));
    };
    forged(&v::ResponseV4::schema);
    forged(&v::ResponseV4::composition);
    forged(&v::ResponseV4::reason);
    forged(&v::ResponseV4::benefit);
    forged(&v::ResponseV4::assurance);
    forged(&v::ResponseV4::semantics);
    forged(&v::ResponseV4::validation);
    // Exactly sized compact+LF writer boundaries, independent of parser caps.
    value->request_id.clear();
    const auto empty = value->to_bytes();
    require(empty && empty->size() < 16383);
    for (const auto n :
         {std::size_t{16383}, std::size_t{16384}, std::size_t{16385}}) {
      value->request_id.assign(n - empty->size(), 'a');
      const auto encoded = value->to_bytes();
      require((n <= 16384) == encoded.has_value());
      if (encoded) require(encoded->size() == n);
      require(v::serialize_value(*value).has_value());
    }
    const auto audit_expected =
        read(root + "/checked-run-audit.composed.synthetic.v2.json");
    // Input storage is overwritten/freed, plan is moved twice and destroyed;
    // the returned owning snapshot must retain byte-identical disclosures.
    const auto snapshot = [&]() -> std::expected<v::RunAuditV4, p::Error> {
      auto request =
          read(root + "/assessment-request.composed.synthetic.v4.json");
      auto reply = response;
      auto checked = v::check_admitted_v4(request, reply, 1800000000ULL);
      require(checked.has_value());
      request.assign(request.size(), 'x');
      reply.assign(reply.size(), 'x');
      request.clear();
      request.shrink_to_fit();
      reply.clear();
      reply.shrink_to_fit();
      auto first = std::move(*checked);
      auto other = v::check_admitted_v4(
          read(root + "/assessment-request.baseline.synthetic.v4.json"),
          read(root + "/run-response.baseline.synthetic.v4.json"),
          1800000000ULL);
      require(other.has_value());
      *other = std::move(first);
      require(other->response().to_bytes() ==
              std::expected<std::string, p::Error>{response});
      return other->audit();
    }();
    require(snapshot.has_value());
    require(v::serialize_value(*snapshot) ==
            std::expected<std::string, p::Error>{audit_expected});
    // Modifying passive audit fields cannot construct or mutate checked
    // custody.
    auto changed = *snapshot;
    changed.applied.request_id = "passive";
    require(v::serialize_value(changed) != v::serialize_value(*snapshot));
    // Both arms include matching optional live+report attachments. Every
    // allocation budget must either refuse, throw general bad_alloc, or admit
    // only once the full call succeeds; infrastructure exceptions never escape
    // and never become an accepted Baseline ConfigurationMismatch reason.
    const auto request =
        read(root + "/assessment-request.composed.synthetic.v4.json");
    allocation_faults(request, response);
    auto fallback = v::decode_response(response);
    require(fallback.has_value());
    fallback->composition = p::strategy::Composition::Baseline;
    fallback->reason = v::ReasonV4::PrivateConservativePolicy;
    fallback->semantics = p::strategy::SemanticsV3::BaselineCustomerMethod;
    const auto fallback_bytes = fallback->to_bytes();
    require(fallback_bytes.has_value());
    allocation_faults(request, *fallback_bytes);
    allocation_faults(
        read(root + "/assessment-request.baseline.synthetic.v4.json"),
        read(root + "/run-response.baseline.synthetic.v4.json"));
    const auto plan = v::check_admitted_v4(request, response, 1800000000ULL);
    require(plan.has_value());
    const auto profile_digest = plan->profile_sha256();
    require(profile_digest.has_value());
    accessor_faults(
        [&] { return plan->profile_sha256(); },
        [&](const auto& digest) { require(digest == *profile_digest); });
    accessor_faults(
        [&] { return plan->audit(); },
        [&](const auto& audit) {
          require(v::serialize_value(audit) ==
                  std::expected<std::string, p::Error>{audit_expected});
        });
    std::cout << "m2f4_admission_test_ok\n";
    return 0;
  } catch (...) {
    std::cerr << "m2f4_admission_test_failure\n";
    return 1;
  }
}
