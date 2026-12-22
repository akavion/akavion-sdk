#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

#include "strategy_config_fixture.h"
#include "strategy_config_operations.h"
namespace {
using namespace akavion::protocol;
template <typename T>
concept PolicyDecode = requires { assessment::decode_scalar<T>("null"); };
template <typename T>
concept ConfigDecode = requires { strategy::decode_config_scalar<T>("null"); };
static_assert(PolicyDecode<assessment::Permission> && !PolicyDecode<int> &&
              !PolicyDecode<strategy::Composition>);
static_assert(ConfigDecode<strategy::Composition> &&
              ConfigDecode<strategy::ConfigSchemaV4> && !ConfigDecode<int> &&
              !ConfigDecode<assessment::Permission>);
void verify() {
  using m2e2_test::check;
  const auto p = assessment::Policy::parse(m2e2_test::policy);
  check(p && p->canonical_bytes() == m2e2_test::policy);
  const auto baseline =
      strategy::StrategyConfigV2::parse(m2e2_test::baseline_v2);
  const auto fusion = strategy::StrategyConfigV2::parse(m2e2_test::fusion_v2);
  check(baseline && fusion && baseline->semantics == fusion->semantics);
  check(fusion->canonical_bytes() == m2e2_test::fusion_v2);
  auto permissive = *fusion;
  permissive.capabilities = {false, false, false, 64, 1024};
  check(bool(permissive.validate()));
  auto cpu = *baseline;
  cpu.capabilities = {false, false, false, 0, 0};
  check(bool(cpu.validate()));
  for (auto raw : {m2e2_test::baseline_v3, m2e2_test::composed_v3}) {
    const auto config = strategy::StrategyConfigV3::parse(raw);
    check(config && config->canonical_bytes() == raw);
    check(config->sha256() == (raw == m2e2_test::baseline_v3
                                   ? m2e2_test::baseline_v3_sha256
                                   : m2e2_test::composed_v3_sha256));
    const auto any = strategy::parse_any(raw);
    check(any && std::holds_alternative<strategy::StrategyConfigV3>(*any) &&
          strategy::serialize_value(*any) == raw);
  }
  auto composed = *strategy::StrategyConfigV3::parse(m2e2_test::composed_v3);
  composed.required_evidence.clear();
  check(bool(composed.validate()));
  composed.semantics = strategy::SemanticsV3::DirectComposedExact;
  check(!composed.validate() && strategy::serialize_value(composed) &&
        !composed.canonical_bytes() && !composed.sha256());
  composed.methods.assign(200, strategy::MethodV3::RescoreFusion);
  const auto long_value = strategy::serialize_value(composed);
  check(long_value && long_value->size() > strategy::max_config_bytes);
  // A shorter invalid sequence still has the full derived DTO surface.
  composed.methods.assign(20, strategy::MethodV3::RescoreFusion);
  const auto shorter = strategy::serialize_value(composed);
  const auto again = strategy::decode_config_v3(*shorter);
  check(again && *again == composed && !again->validate());
  // Deliberately forge fixed-underlying enums to verify fail-closed APIs.
  // NOLINTBEGIN(clang-analyzer-optin.core.EnumCastOutOfRange)
  auto forged = *p;
  forged.numerics.bitwise = static_cast<assessment::Permission>(255);
  check(!forged.validate() && !assessment::serialize_value(forged));
  check(!strategy::semantics(static_cast<strategy::Composition>(255)));
  auto forged_v2 = *baseline;
  forged_v2.framework = static_cast<strategy::Framework>(255);
  check(!forged_v2.validate() && !strategy::serialize_value(forged_v2));
  check(!strategy::serialize_value(static_cast<strategy::EvidenceKind>(255)));
  check(
      !assessment::serialize_value(static_cast<assessment::PolicySchema>(255)));
  // NOLINTEND(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto scalar =
      assessment::decode_scalar<assessment::Permission>(" \"permitted\"\n");
  check(scalar && assessment::serialize_value(*scalar) == "\"permitted\"");

  // StrategyConfigV4 tests: scalar enum, all 16 combinations, canonicalization,
  // SHA-256 digests, and fail-closed rejection cases.
  const auto schema_v4 =
      strategy::decode_config_scalar<strategy::ConfigSchemaV4>(
          " \"akavion.strategy-config.v4\"\n");
  check(schema_v4 && *schema_v4 == strategy::ConfigSchemaV4::V4 &&
        strategy::serialize_value(*schema_v4) ==
            "\"akavion.strategy-config.v4\"");
  // NOLINTBEGIN(clang-analyzer-optin.core.EnumCastOutOfRange)
  strategy::StrategyConfigV4 forged_v4{
      static_cast<strategy::ConfigSchemaV4>(255), {}};
  check(!forged_v4.validate() && !strategy::serialize_value(forged_v4) &&
        !forged_v4.canonical_bytes() && !forged_v4.sha256());
  check(!strategy::serialize_value(static_cast<strategy::ConfigSchemaV4>(255)));
  // NOLINTEND(clang-analyzer-optin.core.EnumCastOutOfRange)

  const auto bool_str = [](bool v) -> std::string_view {
    return v ? "true" : "false";
  };
  std::array<std::string, 16> digests{};
  for (unsigned mask = 0; mask < 16; ++mask) {
    const bool rf = (mask & 1U) != 0;
    const bool rp = (mask & 2U) != 0;
    const bool we = (mask & 4U) != 0;
    const bool fws = (mask & 8U) != 0;
    const strategy::StrategyConfigV4 expected{strategy::ConfigSchemaV4::V4,
                                              {rf, rp, we, fws}};
    check(bool(expected.validate()));
    std::string canonical_expected =
        R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":)";
    canonical_expected += bool_str(rf);
    canonical_expected += R"(,"zero_advantage_row_packing":)";
    canonical_expected += bool_str(rp);
    canonical_expected += R"(,"witness_elision":)";
    canonical_expected += bool_str(we);
    canonical_expected += R"(,"fast_weight_sync":)";
    canonical_expected += bool_str(fws);
    canonical_expected += "}}";
    const auto canonical = expected.canonical_bytes();
    check(canonical && *canonical == canonical_expected);
    const auto parsed = strategy::StrategyConfigV4::parse(*canonical);
    check(parsed && *parsed == expected);
    check(!strategy::parse_any(*canonical));

    // Reordered keys + whitespace must produce identical canonical bytes/hash.
    std::string reordered =
        " \n\t{ \"optimizations\" : { \"fast_weight_sync\": ";
    reordered += bool_str(fws);
    reordered += ", \"witness_elision\": ";
    reordered += bool_str(we);
    reordered += ", \"zero_advantage_row_packing\": ";
    reordered += bool_str(rp);
    reordered += ", \"rescore_fusion\": ";
    reordered += bool_str(rf);
    reordered += R"( }, "schema" : "akavion.strategy-config.v4" } )";
    const auto parsed_reordered = strategy::StrategyConfigV4::parse(reordered);
    check(parsed_reordered && *parsed_reordered == expected);
    check(parsed_reordered->canonical_bytes() == canonical);

    const auto digest = parsed->sha256();
    check(digest && digest->size() == 64 &&
          std::ranges::all_of(*digest, [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
          }));
    check(parsed_reordered->sha256() == digest);
    for (unsigned prev = 0; prev < mask; ++prev) {
      check(digests[prev] != *digest);
    }
    digests[mask] = *digest;
  }

  // Named arms B, C, D, E explicit check.
  const auto arm_b = strategy::StrategyConfigV4::parse(
      R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})");
  const auto arm_c = strategy::StrategyConfigV4::parse(
      R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":true,"zero_advantage_row_packing":true,"witness_elision":false,"fast_weight_sync":false}})");
  const auto arm_d = strategy::StrategyConfigV4::parse(
      R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":true,"fast_weight_sync":true}})");
  const auto arm_e = strategy::StrategyConfigV4::parse(
      R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":true,"zero_advantage_row_packing":true,"witness_elision":true,"fast_weight_sync":true}})");
  check(arm_b && !arm_b->optimizations.rescore_fusion &&
        !arm_b->optimizations.zero_advantage_row_packing &&
        !arm_b->optimizations.witness_elision &&
        !arm_b->optimizations.fast_weight_sync);
  check(arm_c && arm_c->optimizations.rescore_fusion &&
        arm_c->optimizations.zero_advantage_row_packing &&
        !arm_c->optimizations.witness_elision &&
        !arm_c->optimizations.fast_weight_sync);
  check(arm_d && !arm_d->optimizations.rescore_fusion &&
        !arm_d->optimizations.zero_advantage_row_packing &&
        arm_d->optimizations.witness_elision &&
        arm_d->optimizations.fast_weight_sync);
  check(arm_e && arm_e->optimizations.rescore_fusion &&
        arm_e->optimizations.zero_advantage_row_packing &&
        arm_e->optimizations.witness_elision &&
        arm_e->optimizations.fast_weight_sync);

  // Rejection tests for V4.
  constexpr std::string_view valid_v4 =
      R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})";
  for (std::
           string_view
               bad : {
                   // Empty / non-object
                   std::string_view{""},
                   std::string_view{"[]"},
                   std::string_view{"\"akavion.strategy-config.v4\""},
                   // Unknown top-level key
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false},"extra":true})"},
                   // Unknown nested key
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false,"extra":true}})"},
                   // Missing top-level keys
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4"})"},
                   std::string_view{
                       R"({"optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   // Missing each optimization key
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false}})"},
                   // Duplicate keys (plain and unicode-escaped)
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","\u0073chema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"rescore_fusion":true,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"\u0072escore_fusion":true,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   // Duplicate key with missing sibling (still <= field count)
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"\u0072escore_fusion":true,"witness_elision":false,"fast_weight_sync":false}})"},
                   // Non-boolean values for booleans (0, 1, "true", "false",
                   // null)
                   std::
                       string_view{
                           R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":0,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":1,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":"true","zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":"false","zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":null,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   // Wrong schema strings
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v3","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v5","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   std::string_view{
                       R"({"schema":"","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}})"},
                   // Trailing garbage
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}} trailing)"},
                   std::string_view{
                       R"({"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}},)"},
               }) {
    check(!strategy::StrategyConfigV4::parse(bad));
    check(!strategy::decode_config_v4(bad));
  }

  // Exact 4096-byte boundary: 4096 bytes accepted, 4097 bytes rejected.
  std::string at_cap(strategy::max_config_bytes - valid_v4.size(), ' ');
  at_cap += valid_v4;
  check(at_cap.size() == strategy::max_config_bytes);
  check(bool(strategy::StrategyConfigV4::parse(at_cap)));
  std::string over_cap = " " + at_cap;
  check(over_cap.size() == strategy::max_config_bytes + 1);
  check(!strategy::StrategyConfigV4::parse(over_cap));
  check(!strategy::decode_config_v4(over_cap));
}
}  // namespace
int main() {
  try {
    verify();
    return 0;
  } catch (...) {
    std::cerr << "m2e2_strategy_test_failure\n";
    return 1;
  }
}
