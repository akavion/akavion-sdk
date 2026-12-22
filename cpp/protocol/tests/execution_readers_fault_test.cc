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

#include "akavion/protocol/execution_readers.h"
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
namespace e = p::execution;
namespace {
void require(bool value) {
  if (!value) throw std::runtime_error("m2g3_allocation_test_failure");
}
std::string read(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("m2g3_fixture_unavailable");
  return {std::istreambuf_iterator<char>{stream},
          std::istreambuf_iterator<char>{}};
}
struct FaultScope {
  explicit FaultScope(std::size_t budget) {
    allocation_failure::remaining = budget;
  }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
template <typename Operation>
std::size_t count(Operation operation) {
  allocation_failure::attempts = 0;
  allocation_failure::counting = true;
  try {
    operation();
  } catch (...) {
    allocation_failure::counting = false;
    throw;
  }
  allocation_failure::counting = false;
  const auto result = allocation_failure::attempts;
  require(result <
          16384);  // ordinary bounded fault sequence, never a campaign.
  return result;
}
template <typename Operation, typename After>
std::size_t checkpoints(Operation operation, After after) {
  const auto complete = count(operation);
  require(complete > 0);
  std::size_t exceptions = 0;
  for (std::size_t budget = 0; budget <= complete; ++budget) {
    try {
      const FaultScope fault(budget);
      operation();
    } catch (const std::bad_alloc&) {
      ++exceptions;
    }
    // No assertions/logging allocations occur inside injected fault scope.
    after();  // uninjected; object remains safe to inspect/assign/destroy.
  }
  std::cout << "allocation_checkpoints=" << complete
            << " escaping_bad_alloc=" << exceptions << "\n";
  return exceptions;
}
void representable_or_valueless(const e::LocalTrainingManifest& owner) {
  const auto bytes = e::serialize_value(owner);
  if (owner.view().valueless_by_exception()) {
    require(!bytes && bytes.error() == p::Error::InvalidArtifact);
  } else {
    // Partial assignment has no Rust strong guarantee. Valid UTF-8 enum/string
    // members must remain serializable, but exact old/new bytes aren't
    // asserted.
    require(bytes.has_value());
  }
}
void owner_faults(const e::LocalTrainingManifest& source) {
  const auto original = e::serialize_value(source);
  require(original.has_value());
  const auto copy_failures = checkpoints(
      [&] {
        auto copy = source;
        auto contents = std::move(copy).take();
        (void)contents;
      },
      [&] { require(e::serialize_value(source) == original); });
  require(copy_failures > 0);
  // Same-alternative copy assignment can partially update fields on bad_alloc;
  // only valid/destructible/assignable and source integrity are required.
  const auto empty_same_variant = [&] {
    return std::visit(
        [](const auto& item) {
          using T = std::remove_cvref_t<decltype(item)>;
          return e::LocalTrainingManifest{T{}};
        },
        source.view());
  };
  const auto assignment_count = count([&] {
    auto destination = empty_same_variant();
    destination = source;
  });
  require(assignment_count > 0);
  std::size_t assignment_failures = 0;
  for (std::size_t budget = 0; budget <= assignment_count; ++budget) {
    auto destination = empty_same_variant();
    try {
      const FaultScope fault(budget);
      destination = source;
    } catch (const std::bad_alloc&) {
      ++assignment_failures;
    }
    representable_or_valueless(destination);
    require(e::serialize_value(source) == original);
    destination = source;
    require(e::serialize_value(destination) == original);
  }
  require(assignment_failures > 0);
  // Different-alternative assignment can be implementation-dependent. Observe
  // valueless honestly, guard its writer if observed, and recover by
  // assignment.
  e::HistoricalManifestV1 empty;
  std::size_t observed_valueless = 0;
  std::size_t different_assignment_failures = 0;
  const auto complete = count([&] {
    e::LocalTrainingManifest destination{empty};
    destination = source;
  });
  for (std::size_t budget = 0; budget <= complete; ++budget) {
    e::LocalTrainingManifest destination{empty};
    try {
      const FaultScope fault(budget);
      destination = source;
    } catch (const std::bad_alloc&) {
      ++different_assignment_failures;
    }
    if (destination.view().valueless_by_exception()) ++observed_valueless;
    representable_or_valueless(destination);
    destination = source;
    require(e::serialize_value(destination) == original);
  }
  // Direct native Value emplace uses only the existing alternatives. Whether
  // it preserves the previous alternative on copy failure is implementation-
  // dependent; report observations without requiring valueless construction.
  const auto emplace_count = count([&] {
    e::LocalTrainingManifest::Value candidate{empty};
    std::visit(
        [&](const auto& item) {
          using T = std::remove_cvref_t<decltype(item)>;
          candidate.template emplace<T>(item);
        },
        source.view());
  });
  std::size_t emplace_valueless = 0;
  std::size_t emplace_failures = 0;
  for (std::size_t budget = 0; budget <= emplace_count; ++budget) {
    e::LocalTrainingManifest::Value candidate{empty};
    try {
      const FaultScope fault(budget);
      std::visit(
          [&](const auto& item) {
            using T = std::remove_cvref_t<decltype(item)>;
            candidate.template emplace<T>(item);
          },
          source.view());
    } catch (const std::bad_alloc&) {
      ++emplace_failures;
    }
    if (candidate.valueless_by_exception()) ++emplace_valueless;
    e::LocalTrainingManifest owner{std::move(candidate)};
    representable_or_valueless(owner);
    owner = source;
    require(e::serialize_value(owner) == original);
  }
  std::cout << "different_assignment_bad_alloc="
            << different_assignment_failures
            << " emplace_bad_alloc=" << emplace_failures << "\n";
  std::cout << "emplace_valueless_observations=" << emplace_valueless
            << " (zero allowed; no forced throwing alternative)\n";
  // All alternatives are nothrow movable. libc++ may copy a temporary then
  // move, preserving the old alternative on exception. Zero observations is
  // expected/allowed; no deliberate UB/backdoor/throwing alternative added.
  std::cout << "valueless_observations=" << observed_valueless
            << " (implementation-dependent; zero does not cover guard path)\n";
  // No injection should be consumed by moving existing owned string/variant.
  auto copy = source;
  {
    const FaultScope fault(0);
    auto moved = std::move(copy);
    copy = std::move(moved);
  }
  require(e::serialize_value(copy) == original);
  const auto& borrowed = copy.view();
  require(borrowed.index() == source.view().index());
  // The borrowed reference is not accessed after moving/assigning its owner.
  auto moved = std::move(copy);
  require(e::serialize_value(moved) == original);
  copy = source;  // moved-from owner remains assignable.
  require(e::serialize_value(copy) == original);
}
}  // namespace
#define AKAVION_NOTHROW_MOVE(T)                           \
  static_assert(std::is_nothrow_move_constructible_v<T>); \
  static_assert(std::is_nothrow_move_assignable_v<T>);
AKAVION_NOTHROW_MOVE(e::NativeBinding)
AKAVION_NOTHROW_MOVE(e::HistoricalManifestV1)
AKAVION_NOTHROW_MOVE(e::ExecutionManifest)
AKAVION_NOTHROW_MOVE(e::ExecutionManifestV3)
AKAVION_NOTHROW_MOVE(e::ExecutionManifestV4)
AKAVION_NOTHROW_MOVE(e::ProductiveProfileBinding)
AKAVION_NOTHROW_MOVE(e::ProductiveProfileBindingV3)
AKAVION_NOTHROW_MOVE(e::LocalTrainingManifest::Value)
AKAVION_NOTHROW_MOVE(e::LocalTrainingManifest)
#undef AKAVION_NOTHROW_MOVE
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const std::string base = argv[1];
    for (const std::string_view name :
         {"synthetic/manifest-v2.source-labelled.json",
          "synthetic/manifest-v3.source-labelled.json",
          "original-v4/manifest.composed.synthetic.v4.json",
          "source-derived/historical-v1.from-R-pilot-test.json"}) {
      const auto bytes = read(base + "/" + std::string(name));
      auto parsed = e::LocalTrainingManifest::parse(bytes);
      require(parsed.has_value());
      owner_faults(*parsed);
      checkpoints(
          [&] {
            auto value = e::LocalTrainingManifest::parse(bytes);
            // Allocate no test assertion failure while the fault budget is
            // active.
            (void)value;
          },
          [&] { require(e::LocalTrainingManifest::parse(bytes).has_value()); });
      checkpoints(
          [&] {
            const auto result = e::serialize_value(*parsed);
            (void)result;
          },
          [&] { require(e::serialize_value(*parsed).has_value()); });
    }
    for (const std::string_view name :
         {"synthetic/profile-local-v2.source-labelled.json",
          "original-v4/profile-local.synthetic.v3.json"}) {
      const auto bytes = read(base + "/" + std::string(name));
      if (name.starts_with("synthetic")) {
        const auto source = e::ProductiveProfileBinding::parse(bytes);
        require(source.has_value());
        checkpoints(
            [&] {
              auto copy = *source;
              auto moved = std::move(copy);
              (void)moved;
            },
            [&] { require(e::serialize_value(*source).has_value()); });
      } else {
        const auto source = e::ProductiveProfileBindingV3::parse(bytes);
        require(source.has_value());
        checkpoints(
            [&] {
              auto copy = *source;
              auto moved = std::move(copy);
              (void)moved;
            },
            [&] { require(e::serialize_value(*source).has_value()); });
      }
    }
    std::cout << "m2g3_reader_ordinary_allocation_checkpoints_ok\n";
  } catch (...) {
    allocation_failure::remaining.reset();
    allocation_failure::counting = false;
    std::cerr << "m2g3_allocation_test_failure\n";
    return 2;
  }
}
