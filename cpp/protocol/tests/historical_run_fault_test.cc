// Test-only C++ allocation injection, standard allocation in the unit/driver.
// malloc/free replacement reduces ASan allocation-pair checking in this binary
// only. Aligned/OpenSSL/provider/OS failures are outside this injection domain.
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>

#include "historical_run_test_support.h"
namespace allocation_failure {
thread_local std::optional<std::size_t> remaining;
thread_local bool counting{};
thread_local std::size_t attempts{};
thread_local std::size_t caught{};
}  // namespace allocation_failure
void* operator new(std::size_t size) {
  if (allocation_failure::counting) ++allocation_failure::attempts;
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

namespace p = akavion::protocol;
namespace t = p::historical_test;
struct FaultScope {
  explicit FaultScope(std::size_t n) { allocation_failure::remaining = n; }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
template <typename Op, typename Verify>
void checkpoints(Op op, Verify verify) {
  bool done = false;
  for (std::size_t n = 0; n < 8192; ++n) {
    bool success = false;
    try {
      const FaultScope scope(n);
      success = op();
    } catch (const std::bad_alloc&) {
      ++allocation_failure::caught;
    }
    verify();
    if (success) {
      done = true;
      break;
    }
  }
  t::require(done);
}
int main(int argc, char** argv) {
  try {
    t::require(argc == 2);
    const auto fixture = t::synthetic(argv[1]);
    constexpr std::uint64_t now = 1800000000;
    auto source = p::assessment::Request::parse(fixture.request, now);
    t::require(source.has_value());
    auto original = p::assessment::Request::parse(
        t::load(std::string(argv[1]) + "/cpp/tests/fixtures/planning-service/"
                                       "assessment-request.synthetic.v1.json"),
        now);
    t::require(original.has_value());
    auto target = *original;
    bool copy_done = false;
    for (std::size_t n = 0; n < 8192; ++n) {
      bool success = false;
      try {
        const FaultScope scope(n);
        target = *source;
        success = true;
      } catch (const std::bad_alloc&) {
        ++allocation_failure::caught;
      }
      t::require(target == (success ? *source : *original));
      if (success) {
        copy_done = true;
        break;
      }
    }
    t::require(copy_done);
    // Assertions run after disabling allocation faults, so an assertion's own
    // diagnostic allocation cannot be mistaken for the injected bad_alloc.
    bool unexpected_error = false;
    const auto verify = [&] {
      t::require(target == *source && !unexpected_error);
    };
    checkpoints(
        [&] {
          auto value = p::assessment::Request::parse(fixture.request, now);
          if (!value && value.error() != p::Error::InvalidArtifact)
            unexpected_error = true;
          return value.has_value();
        },
        verify);
    std::size_t invalid = 0;
    checkpoints(
        [&] {
          auto value =
              p::run::check_response(fixture.request, fixture.baseline, now);
          if (!value) {
            if (value.error() != p::Error::InvalidArtifact)
              unexpected_error = true;
            ++invalid;
          }
          return value.has_value();
        },
        verify);
    t::require(invalid > 0);
    // Successful-domain fusion must throw a distinct native channel when digest
    // hex allocation fails; it cannot become a Baseline prerequisite reason.
    std::size_t native_failures = 0;
    bool completed = false;
    for (std::size_t n = 0; n < 8192; ++n) {
      bool success = false;
      try {
        const FaultScope scope(n);
        auto value = p::run::fusion_prerequisites(*source, now);
        success = value.has_value();
        if (!success) unexpected_error = true;
      } catch (const std::bad_alloc&) {
        ++allocation_failure::caught;
      } catch (const p::run::PrerequisiteEvaluationFailure&) {
        ++native_failures;
      }
      verify();
      if (success) {
        completed = true;
        break;
      }
    }
    t::require(completed && native_failures > 0);
    auto checked =
        p::run::check_admitted(fixture.request, fixture.response, now);
    t::require(checked.has_value());
    const auto before = p::run::serialize_value(checked->audit());
    t::require(before.has_value());
    checkpoints(
        [&] {
          const auto audit = checked->audit();
          const auto bytes = p::run::serialize_value(audit);
          return bytes && *bytes == *before;
        },
        [&] {
          t::require(checked->response().strategy ==
                         p::run::Strategy::RescoreFusion &&
                     checked->profile_sha256() == t::digest(source->profile()));
        });
    auto audit = checked->audit();
    auto moved = std::move(*checked);
    t::require(audit.applied == moved.response());
    t::require(allocation_failure::caught > 0);
    std::cout << "historical_run_faults_ok\n";
  } catch (...) {
    std::cerr << "historical_run_fault_failure\n";
    return 2;
  }
}
