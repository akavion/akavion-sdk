// Ordinary allocation/copy/move/cleanup tests, separate executable.
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include "run_intent_test_support.h"
// Reviewed M2g1/M2g2 test-only pattern. malloc/free replacement weakens ASan
// new/delete mismatch detection HERE. Ordinary unit/driver keep standard new.
// Not a custom production allocator; aligned allocations, malloc inside Glaze/
// libc++/crypto/provider, OS faults and allocator-internal paths aren't
// injected.
namespace allocation_failure {
thread_local std::optional<std::size_t> remaining;
thread_local bool counting{};
thread_local std::size_t attempts{};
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
namespace r = p::run;
namespace t = p::m2h1_test;
namespace {
void require(bool value) {
  if (!value) throw std::runtime_error("m2h1_run_intent_fault_failure");
}
struct FaultScope {
  explicit FaultScope(std::size_t budget) {
    allocation_failure::remaining = budget;
  }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
template <typename Op>
std::size_t count(Op operation) {
  allocation_failure::attempts = 0;
  allocation_failure::counting = true;
  bool success = false;
  try {
    success = operation();
  } catch (...) {
    allocation_failure::counting = false;
    throw;
  }
  allocation_failure::counting = false;
  require(success);
  require(allocation_failure::attempts < 16384);
  return allocation_failure::attempts;
}
template <typename Op, typename After>
void checkpoints(Op operation, After after) {
  const auto complete = count(operation);
  require(complete > 0);
  std::size_t escaped = 0;
  for (std::size_t budget = 0; budget <= complete; ++budget) {
    bool completed = false;
    bool success = false;
    try {
      const FaultScope fault(budget);
      success = operation();
      completed = true;
    } catch (const std::bad_alloc&) {
      ++escaped;
    }
    // Check outside fault injection so a failing assertion cannot allocate
    // and masquerade as the expected bad_alloc.
    if (completed) require(success);
    after();
  }
  require(escaped > 0);
  std::cout << "checkpoints=" << complete << " bad_alloc=" << escaped << '\n';
}
}  // namespace
int main() {
  try {
    auto source = t::live(9);  // raw permissive vector; intrinsically invalid
    source.trial_id.assign(256, 's');
    source.profile_sha256.assign(256, 'p');
    source.report_sha256.assign(256, 'r');
    const auto original = r::serialize_value(source);
    require(original.has_value());
    checkpoints(
        [&] {
          auto copy = source;
          const auto equal = copy == source;
          copy.pairs.clear();
          return equal && copy.pairs.empty();
        },
        [&] { require(r::serialize_value(source) == original); });
    checkpoints(
        [&] {
          const auto result = r::decode_value<r::Live>(*original);
          return result && *result == source;
        },
        [&] { require(r::decode_value<r::Live>(*original).has_value()); });
    checkpoints(
        [&] {
          const auto result = r::serialize_value(source);
          return result == original;
        },
        [&] { require(r::serialize_value(source) == original); });
    const auto complete = count([&] {
      r::Live target;
      target = source;
      return target == source;
    });
    require(complete > 0);
    std::size_t escaped = 0;
    for (std::size_t budget = 0; budget <= complete; ++budget) {
      r::Live target;
      bool completed = false;
      try {
        const FaultScope fault(budget);
        target = source;
        completed = true;
      } catch (const std::bad_alloc&) {
        ++escaped;
      }
      if (completed) require(target == source);
      // Partial assignment permitted; require source custody and recovery only.
      require(r::serialize_value(target).has_value());
      require(r::serialize_value(source) == original);
      target = source;
      require(target == source);
    }
    require(escaped > 0);
    r::Intent intent;
    intent.live = source;
    intent.costs = t::costs();
    const auto intent_bytes = r::serialize_value(intent);
    require(intent_bytes.has_value());
    checkpoints(
        [&] {
          const auto result = r::decode_value<r::Intent>(*intent_bytes);
          return result && *result == intent;
        },
        [&] { require(r::serialize_value(intent) == intent_bytes); });
    auto copy = source;
    {
      const FaultScope fault(0);
      auto moved = std::move(copy);
      copy = std::move(moved);
    }
    require(copy == source);
    std::cout << "m2h1_run_intent_sampled_allocation_checkpoints_ok\n";
  } catch (...) {
    allocation_failure::remaining.reset();
    allocation_failure::counting = false;
    std::cerr << "m2h1_run_intent_fault_failure\n";
    return 2;
  }
}
