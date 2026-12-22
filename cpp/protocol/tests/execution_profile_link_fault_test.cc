// Isolated sampled ordinary allocation faults, not a campaign.
// malloc/free replacements weaken ASan new/delete mismatch checks HERE ONLY.
// Standard unit/driver retain normal allocators. No aligned allocations,
// OpenSSL/provider-internal malloc, libc++ internals or OS faults are injected.
#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>
#include <string>

#include "../src/execution_profile_link_local.h"
#include "akavion/protocol/execution_profile_link.h"
#include "execution_profile_link_test_support.h"
#include "profile_fixture.h"
namespace faults {
thread_local std::optional<std::size_t> remaining;
thread_local bool counting{};
thread_local std::size_t attempts{};
}  // namespace faults
void* operator new(std::size_t size) {
  if (faults::counting) ++faults::attempts;
  if (faults::remaining) {
    if (*faults::remaining == 0) throw std::bad_alloc{};
    --*faults::remaining;
  }
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
namespace p = akavion::protocol;
namespace e = p::execution;
namespace t = m2g5_test;
namespace {
struct Scope {
  explicit Scope(std::size_t budget) { faults::remaining = budget; }
  ~Scope() { faults::remaining.reset(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};
template <typename F>
std::size_t count(F operation) {
  faults::attempts = 0;
  faults::counting = true;
  try {
    operation();
  } catch (...) {
    faults::counting = false;
    throw;
  }
  faults::counting = false;
  return faults::attempts;
}
}  // namespace
int main() {
  try {
    const std::string profile(m2d_test::v1);
    const auto parsed = p::profile::ProfileSummary::parse(profile);
    t::require(parsed.has_value());
    const auto local = t::link(profile, parsed->profile_id);
    const auto operation = [&] {
      return e::check_profile_link(local, profile, profile);
    };
    t::require(operation().has_value());
    // Only fixed samples, not allocation-index enumeration or an exhaustive
    // claim.
    bool escaped = false;
    for (const auto budget : std::array<std::size_t, 4>{0, 1, 4, 16}) {
      try {
        const Scope inject(budget);
        auto result = operation();
        t::require(result || result.error() == p::Error::InvalidArtifact);
      } catch (const std::bad_alloc&) {
        escaped = true;
      }
      t::require(operation().has_value());
      t::require(profile == m2d_test::v1);
    }
    t::require(escaped);
    // Observe actual allocations of the exact pre-crypto prefix, retaining all
    // owning locals through the count. Fail the test if expected trace differs;
    // never silently move a checkpoint or invent a successful digest.
    const auto prefix = count([&] {
      auto a = e::profile_link_detail::parse_local(local);
      auto b = p::profile::ProfileSummary::parse(profile);
      auto c = p::profile::ProfileSummary::parse(profile);
      t::require(a && b && c);
    });
    const auto whole = count([&] { t::require(operation().has_value()); });
    t::require(whole ==
               prefix + 2);  // Actual State + 64-byte lower_hex string.
    for (const auto budget : std::array<std::size_t, 2>{prefix, prefix + 1}) {
      std::expected<void, p::Error> result;
      {
        const Scope inject(budget);
        result = operation();
      }
      t::require(!result && result.error() == p::Error::InvalidArtifact);
      t::require(operation().has_value());
    }
    // Direct real-wrapper failure controls, no fake digest success path.
    {
      const Scope inject(0);
      const auto result = p::crypto::sha256(
          {reinterpret_cast<const std::uint8_t*>(profile.data()),
           profile.size()});
      t::require(!result &&
                 result.error() == p::crypto::Error::AllocationFailure);
    }
    const auto digest = p::crypto::sha256(
        {reinterpret_cast<const std::uint8_t*>(profile.data()),
         profile.size()});
    t::require(digest.has_value());
    {
      const Scope inject(0);
      const auto result = p::crypto::lower_hex(*digest);
      t::require(!result &&
                 result.error() == p::crypto::Error::AllocationFailure);
    }
    std::cout << "m2g5_profile_link_sampled_fault_ok\n";
    return 0;
  } catch (...) {
    std::cerr << "m2g5_profile_link_sampled_fault_failure\n";
    return 2;
  }
}
