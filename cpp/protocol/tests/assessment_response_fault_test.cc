// Test-only C++ allocation injection, standard allocation in the unit/driver.
// malloc/free replacement reduces ASan allocation-pair checking in this binary
// only. Aligned/OpenSSL/provider/OS failures are outside this injection domain.
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>

#include "assessment_response_test_support.h"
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
namespace a = p::assessment;
namespace t = p::assessment_response_test;
struct FaultScope {
  explicit FaultScope(std::size_t n) { allocation_failure::remaining = n; }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
int main(int argc, char** argv) {
  try {
    t::require(argc == 2);
    const auto dir =
        std::string(argv[1]) + "/cpp/protocol/tests/fixtures/m2h3/";
    const t::Fixture f{t::load(dir + "request-with-timing.synthetic.v1.json"),
                       t::load(dir + "response-with-timing.synthetic.v1.json")};
    constexpr std::uint64_t now = 1800000000;
    auto checked = a::check_response(f.request, f.response, now);
    t::require(checked.has_value());
    const auto expected = checked->response();
    auto different = expected;
    ++different.issued_at;
    ++different.expires_at;
    auto bytes = different.to_bytes();
    t::require(bytes.has_value());
    auto other = a::check_response(f.request, *bytes, now);
    t::require(other.has_value());
    auto target = *other;
    bool copy_done = false;
    for (std::size_t n = 0; n < 8192; ++n) {
      bool success = false;
      try {
        const FaultScope scope(n);
        target = *checked;
        success = true;
      } catch (const std::bad_alloc&) {
        ++allocation_failure::caught;
      }
      // Verify only outside injection. A check diagnostic must not be swallowed
      // as an expected bad_alloc, and a failed assignment preserves the old
      // value.
      t::require(target.response() == (success ? expected : different));
      if (success) {
        copy_done = true;
        break;
      }
    }
    t::require(copy_done);
    bool completed = false;
    std::size_t invalid = 0;
    for (std::size_t n = 0; n < 8192; ++n) {
      std::optional<a::Advice> success;
      std::optional<p::Error> error;
      try {
        const FaultScope scope(n);
        auto v = a::check_response(f.request, f.response, now);
        if (v)
          success = std::move(*v);
        else
          error = v.error();
      } catch (const std::bad_alloc&) {
        ++allocation_failure::caught;
      }
      t::require(target.response() == expected &&
                 checked->response() == expected);
      if (error) {
        t::require(*error == p::Error::InvalidArtifact);
        ++invalid;
      }
      if (success) {
        t::require(success->response() == expected && !success->measurement());
        completed = true;
        break;
      }
    }
    t::require(completed && allocation_failure::caught > 0 && invalid > 0);
    // One uninstrumented exact success after every injection series.
    auto final = a::check_response(f.request, f.response, now);
    t::require(final && final->response() == expected);
    std::cout << "assessment allocation faults, strong Advice assignment and "
                 "exact successful result passed\n";
  } catch (...) {
    std::cerr << "assessment_response_fault_failure\n";
    return 2;
  }
}
