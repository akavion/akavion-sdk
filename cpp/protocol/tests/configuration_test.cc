#include "akavion/protocol/configuration.h"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

#include "akavion/protocol/strategy_reference.h"
#include "configuration_fixture.h"
#include "profile_fixture.h"
namespace {
using namespace akavion::protocol;
template <typename T>
concept CanDecodeScalar =
    requires(std::string_view bytes) { strategy::decode_scalar<T>(bytes); };
template <typename T>
concept CanSerializeScalar =
    requires(T value) { strategy::serialize_value(value); };
enum class UnsupportedScalar : std::uint8_t { Value };
static_assert(CanDecodeScalar<strategy::OnUnavailable> &&
              CanDecodeScalar<strategy::VersionState> &&
              CanDecodeScalar<strategy::VersionAction>);
static_assert(CanSerializeScalar<strategy::OnUnavailable> &&
              CanSerializeScalar<strategy::VersionState> &&
              CanSerializeScalar<strategy::VersionAction>);
static_assert(!CanDecodeScalar<int> && !CanDecodeScalar<UnsupportedScalar>);
static_assert(!CanSerializeScalar<int> &&
              !CanSerializeScalar<UnsupportedScalar>);
void check(bool okay) {
  if (!okay) {
    std::cerr << "configuration_test_failure\n";
    std::exit(1);
  }
}
}  // namespace
int main() {
  try {
    static_assert(
        !std::is_default_constructible_v<strategy::QualifiedStrategyName>);
    static_assert(!std::is_default_constructible_v<strategy::StrategyRef>);
    auto bytes = std::string(m2e1_test::configuration);
    auto value = run_v4::configuration(bytes);
    bytes.clear();
    bytes.shrink_to_fit();
    if (!value) return 1;
    const auto copy = *value;
    auto moved = std::move(*value);
    check(copy == moved && moved.validate().has_value());
    check(run_v4::serialize_value(moved) == m2e1_test::configuration);
    moved.lifecycle.cycle_steps = std::numeric_limits<std::uint64_t>::max();
    check(moved.validate().has_value());
    moved.geometry.num_generations = 0;
    check(!moved.validate());
    moved = copy;
    moved.geometry.steps_per_generation =
        std::numeric_limits<std::uint64_t>::max();
    check(!moved.validate());
    moved = copy;
    moved.method.lora_rank_log2 = 20;
    moved.method.weight_sync = profile::EngineWeightSync::PeftOutOfPlace;
    check(moved.validate().has_value());
    moved.observed.custom_forward_semantics = true;
    moved.method.loss_kernel = profile::LossKernel::Other;
    check(moved.validate().has_value());
    moved.model.params_log2 = 64;
    check(!moved.validate());
    const auto encoded = run_v4::serialize_value(moved);
    if (!encoded) return 1;
    const auto decoded = run_v4::decode_value(*encoded);
    check(decoded && *decoded == moved && !decoded->validate());
    const auto projected = run_v4::configuration(m2d_test::v2);
    if (!projected) return 1;
    check(!projected->validate());
    const auto written = run_v4::serialize_value(*projected);
    if (!written) return 1;
    const auto reread = run_v4::decode_value(*written);
    check(reread && *reread == *projected);
    check(!run_v4::configuration(*written));
    check(!run_v4::configuration(m2d_test::v1));
    auto selector_bytes = std::string("org-/name--@2147483647");
    auto selector = strategy::QualifiedStrategyName::parse(selector_bytes);
    selector_bytes.clear();
    if (!selector) return 1;
    const auto selector_copy = *selector;
    const auto selector_moved = std::move(*selector);
    check(selector_copy == selector_moved && selector_moved.org() == "org-" &&
          selector_moved.name() == "name--" &&
          selector_moved.version() == strategy::max_version &&
          selector_moved.display() == "org-/name--@2147483647");
    for (auto bad : {"Org/name@1", "org/name@01", "org//name@1",
                     "org/name@2147483648", "org/name@1@2", "-org/name@1"})
      check(!strategy::QualifiedStrategyName::parse(bad));
    const auto id = UuidV4::parse("01234567-89ab-4cde-8fab-0123456789ab");
    if (!id) return 1;
    strategy::StrategyRef reference{*id, 0};
    check(!reference.validate());
    auto wire = strategy::serialize_value(reference);
    if (!wire) return 1;
    const auto ref = strategy::decode_reference(*wire);
    check(ref && *ref == reference && !ref->validate());
    reference.version = strategy::max_version;
    check(reference.validate().has_value());
    reference.version = std::numeric_limits<std::uint32_t>::max();
    check(!reference.validate());
    check(strategy::label(strategy::OnUnavailable{}) == "refuse");
    check(
        !strategy::decode_reference("{\"strategy_id\":\"bad\",\"version\":1}"));
    check(!strategy::decode_scalar<strategy::VersionAction>("{}"));
    // Probe a runtime enumerator, as at an untrusted native boundary. Fixed
    // underlying uint8_t casts are representable, but need semantic refusal.
    volatile std::uint8_t forged = 255;
    check(!strategy::serialize_value(
        static_cast<strategy::OnUnavailable>(forged)));
    moved = copy;
    moved.stack.runtime = static_cast<profile::Runtime>(forged);
    check(!moved.validate());
    check(!run_v4::serialize_value(moved));
    return 0;
  } catch (...) {
    std::cerr << "configuration_test_exception\n";
    return 1;
  }
}
