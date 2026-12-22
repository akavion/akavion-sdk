#include "akavion/protocol/profile.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include "profile_fixture.h"
namespace {
using namespace akavion::protocol::profile;
int failures = 0;
void check(bool valid, const char* message) {
  if (!valid) {
    std::cerr << message << '\n';
    ++failures;
  }
}
}  // namespace
int main() {
  try {
    static_assert(!std::is_default_constructible_v<ProfileArtifact>);
    auto one = ProfileSummary::parse(m2d_test::v1);
    auto two = ProfileSummaryV2::parse(m2d_test::v2);
    check(one && two, "independent Rust fixtures decode");
    if (!one || !two) return 1;
    check(serialize_value(*one) == m2d_test::v1, "v1 compact bytes");
    check(serialize_value(*two) == m2d_test::v2, "v2 compact bytes");
    const auto check_missing_phase = [](std::string_view fixture, auto decode) {
      auto missing_phase = std::string(fixture);
      constexpr std::string_view phase =
          "\"weight_sync\":{\"coverage\":\"not_applicable\",\"total_us\":0,"
          "\"count\":0},";
      const auto offset = missing_phase.find(phase);
      check(offset != std::string::npos, "fixture has required sync phase");
      if (offset == std::string::npos) return;
      missing_phase.erase(offset, phase.size());
      check(!decode(missing_phase),
            "DTO decoding requires timing sync phase before validation");
    };
    check_missing_phase(m2d_test::v1, decode_value_v1);
    check_missing_phase(m2d_test::v2, decode_value_v2);
    auto original = std::string(" \n") + std::string(m2d_test::v2) + "\t";
    auto artifact = ProfileArtifact::parse(original);
    check(artifact && artifact->bytes() == original, "retain whitespace bytes");
    original.assign("destroy caller buffer");
    if (artifact) {
      check(artifact->bytes().starts_with(" \n{"),
            "artifact owns original allocation");
      auto copy = *artifact;
      auto moved = std::move(*artifact);
      check(copy.bytes() == moved.bytes(), "copy owns independent state");
      auto summary = std::move(moved).into_summary();
      check(summary.schema() == "akavion.profile-summary.v2" &&
                summary.runtime() == Runtime::V070 &&
                summary.framework() == Framework::TrlGrpo &&
                summary.created_at() == 1800000000,
            "public variant getters and consuming extraction");
    }
    auto bad = *one;
    bad.rows.generations = std::numeric_limits<std::uint64_t>::max();
    check(!bad.validate() && serialize_value(bad).has_value(),
          "independent DTO writer and validator");
    bad = *one;
    bad.method.weight_sync = EngineWeightSync::PeftOutOfPlace;
    check(!bad.validate(), "sync requires runtime080 supported facts");
    bad = *one;
    bad.created_at = 0;
    check(bad.validate().has_value(), "v1 creation zero allowed");
    auto bad2 = *two;
    bad2.created_at = 0;
    check(!bad2.validate(), "v2 creation zero refused");
    bad2 = *two;
    bad2.lifecycle.horizon_steps = 3;
    check(bad2.validate().has_value(), "productive window reaches horizon");
    bad2.lifecycle.mode = ProductiveMode::EntrypointDisposable;
    check(!bad2.validate(), "entrypoint disposable stops before horizon");
    bad = *one;
    // Deliberately forge a value within the fixed uint8_t representation to
    // verify fail-closed validation and serialization of invalid enum values.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    bad.method.loss_type = static_cast<LossType>(255);
    check(!bad.validate() && !serialize_value(bad), "forged enum fails closed");
    bad = *one;
    bad.geometry.max_completion_length = 17;
    bad.lengths.completion.le_16 = 0;
    bad.lengths.completion.le_32 = 8;
    check(bad.validate().has_value(),
          "disjoint histogram straddling bin accepted");
    bad.geometry.max_completion_length = 16;
    check(!bad.validate(), "histogram strict lower edge");
    check(!ProfileSummary::parse(m2d_test::v2) &&
              !ProfileSummaryV2::parse(m2d_test::v1),
          "version isolation");
    return failures == 0 ? 0 : 1;
  } catch (...) {
    std::cerr << "m2d_profile_test_failure\n";
    return 1;
  }
}
