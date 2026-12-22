#include "akavion/protocol/run_v4_live.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include "run_v4_live_fixture.h"
namespace {
using namespace akavion::protocol;
using namespace run_v4;
void check(bool value, const char* message) {
  if (!value) {
    std::cerr << message << '\n';
    std::abort();
  }
}
template <typename F>
void bad(const LiveV2& good, F mutate) {
  auto value = good;
  mutate(value);
  check(!value.validate(), "typed invalid live must fail validation");
  check(!value.to_bytes(), "typed invalid live must fail artifact writing");
  auto out = serialize_value(value);
  check(bool(out), "representable invalid live must retain DTO serialization");
  if (out->size() <= max_live_bytes) {
    auto dto = decode_value<LiveV2>(*out);
    check(dto && *dto == value, "invalid DTO must survive bounded decoding");
  }
}
template <LiveScalar T>
void scalar(T value) {
  auto out = serialize_value(value);
  check(bool(out), "enum serialization");
  auto again = decode_scalar<T>(*out);
  check(again && *again == value, "enum roundtrip");
  // Deliberately forge a representable underlying value to test refusal.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto forged = static_cast<T>(255);
  check(label(forged).empty() && !serialize_value(forged),
        "forged enum must fail closed");
  check(!decode_scalar<T>("[]"), "wrong enum scalar array must refuse");
}
}  // namespace
int main() {
  try {
    using namespace akavion::protocol;
    using namespace run_v4;
    auto parsed = LiveV2::parse(m2f1_test::golden);
    check(bool(parsed), "independent golden must validate");
    const auto& good = *parsed;
    // Borrowed source may be released immediately: every DTO/string/map is
    // owned.
    auto input = std::string(m2f1_test::golden);
    auto owned = LiveV2::parse(input);
    input.clear();
    input.shrink_to_fit();
    check(owned && *owned == good, "input lifetime independence");
    auto copy = *owned;
    auto moved = std::move(*owned);
    copy.trial_id[0] = '0';
    check(moved == good && copy != moved, "copy/move independent owned state");
    auto canonical = good.to_bytes();
    check(canonical && *canonical == m2f1_test::golden,
          "stable exact evidence output");
    auto compact = serialize_value(good);
    check(compact && *compact + '\n' == *canonical, "DTO output has no LF");
    check(bool(LiveV2::parse(" \n" + *compact + "\t\r\n")),
          "artifact formatting tolerance");
    const auto padded =
        *compact + std::string(max_live_bytes - compact->size(), ' ');
    check(bool(LiveV2::parse(padded)), "inclusive input cap");
    check(!LiveV2::parse(padded + " "), "over input cap");
    check(!decode_value<LiveV2>("[]"),
          "record DTO subset refuses positional array");
    check(!decode_value<ReasonCounts>("[]"), "custom map never accepts array");
    const auto maps = decode_value<ReasonCounts>(
        R"({"tools":0,"first_window":18446744073709551615,"disabled":1})");
    check(bool(maps), "raw map accepts all u64 including zero");
    const auto ordered = serialize_value(*maps);
    check(
        ordered &&
            *ordered ==
                R"({"first_window":18446744073709551615,"tools":0,"disabled":1})",
        "enum declaration map order");
    for (auto raw :
         {R"({"tools":1,"tools":2})", R"({"tools":1,"\u0074ools":2})",
          R"({"unknown":1})", R"({"tools":-0})", R"({"tools":1e0})",
          R"({"tools":18446744073709551616})", R"({"tools":1,})",
          R"({"tools":1 "disabled":1})"})
      check(!decode_value<ReasonCounts>(raw),
            "map duplicate/numeric/syntax refusal");
    ComposedCounters empty{};
    check(bool(empty.validate()), "zero empty partitions are valid");
    empty.nonfinite_state = true;
    empty.complete = false;
    check(bool(empty.validate()),
          "nonfinite/incomplete flags alone do not invalidate counters");
    for (auto value :
         {std::uint64_t{1000000001}, std::numeric_limits<std::uint64_t>::max()})
      bad(good, [&](auto& v) { v.counters.rows = value; });
    for (auto value : {std::uint64_t{0}, std::uint64_t{10000001},
                       std::numeric_limits<std::uint64_t>::max()})
      bad(good, [&](auto& v) {
        v.counters.pinned_batches.values[CoverageReason::Tools] = value;
      });
    bad(good, [](auto& v) { v.created_at = 0; });
    bad(good, [](auto& v) { v.created_at = 4102444801ULL; });
    bad(good, [](auto& v) { v.warmup_steps = 17; });
    bad(good, [](auto& v) { v.window_steps = 65; });
    bad(good,
        [](auto& v) { v.horizon_steps = v.warmup_steps + v.window_steps; });
    bad(good, [](auto& v) { v.horizon_steps = 10000001; });
    bad(good, [](auto& v) { v.all_in_host_wall_us = 86400000001ULL; });
    bad(good, [](auto& v) { v.runtime = profile::Runtime::V070; });
    bad(good, [](auto& v) { v.stack.runtime = profile::Runtime::V070; });
    bad(good, [](auto& v) { v.complete = true; });
    bad(good, [](auto& v) { v.trial_id = "A" + v.trial_id.substr(1); });
    bad(good, [](auto& v) { v.counters.disabled = true; });
    bad(good, [](auto& v) { v.counters.rows++; });
    bad(good, [](auto& v) { v.counters.all_zero_windows++; });
    // A self-reported failed probe is valid when all redundant counts disclose
    // it.
    auto probe = good;
    probe.counters.pinned_windows.values.clear();
    probe.counters.pinned_windows.values[CoverageReason::ProbeFailed] = 1;
    probe.counters.probe_failures = 1;
    probe.counters.disabled = true;
    check(bool(probe.validate()),
          "truthful failed probe valid as refusal input");
    bad(probe, [](auto& v) { v.counters.disabled = false; });
    bad(probe, [](auto& v) { v.counters.probe_failures = 0; });
    bad(good, [](auto& v) {
      v.counters.pinned_batches.values[CoverageReason::FirstWindow] = 1;
      v.counters.rollout_batches++;
    });
    // Profile/device numeric validation is deliberately absent in Rust LiveV2.
    auto permissive = good;
    permissive.device.visible_devices =
        std::numeric_limits<std::uint64_t>::max();
    permissive.device.kind = profile::DeviceKind::Cuda;
    permissive.device.cuda_model = profile::CudaModel::NotApplicable;
    check(bool(permissive.validate()),
          "do not import profile/device admission");
    auto forged = good;
    // Intentionally exercise values that Rust enums cannot represent.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged.schema = static_cast<LiveSchemaV2>(255);
    check(!forged.validate() && !serialize_value(forged) && !forged.to_bytes(),
          "forged record enum refusal");
    forged = good;
    // Intentionally exercise values that Rust enums cannot represent.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged.counters.pinned_batches.values[static_cast<CoverageReason>(255)] = 1;
    check(!forged.validate() && !serialize_value(forged),
          "forged map enum refusal");
    forged = good;
    // Intentionally exercise values that Rust enums cannot represent.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged.stack.python = static_cast<profile::Python>(255);
    check(!forged.validate() && !serialize_value(forged),
          "forged nested enum refusal");
    auto invalid_utf = good;
    invalid_utf.trial_id = std::string(1, static_cast<char>(0xff));
    check(!serialize_value(invalid_utf), "writer rejects non-Rust UTF8 state");
    auto controls = good;
    controls.trial_id = std::string(1, '\x1f');
    const auto controls_out = serialize_value(controls);
    check(controls_out && controls_out->find("\\u001f") != std::string::npos,
          "serde lowercase control escaping");
    auto large = good;
    large.trial_id = std::string(8193, 'a');
    check(
        bool(serialize_value(large)) && !large.validate() && !large.to_bytes(),
        "unbounded raw DTO writer");
    scalar(LiveSchemaV2::V2);
    scalar(LiveScopeV2::CandidateOnly);
    scalar(CoverageReason::Disabled);
    scalar(run::Source::RuntimeObservation);
    scalar(run::Source::TestScaffold);
    scalar(run::Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome);
    return 0;
  } catch (...) {
    std::cerr << "m2f1_live_test_failure\n";
    return 1;
  }
}
