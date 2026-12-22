// Ordinary tests only; no randomized campaign.
// Profile-link contract; design: docs/compatibility.md.
#include "akavion/protocol/execution_profile_link.h"

#include <array>
#include <iostream>
#include <optional>
#include <string>

#include "../src/execution_profile_link_local.h"
#include "execution_profile_link_test_support.h"
#include "profile_fixture.h"
namespace p = akavion::protocol;
namespace e = p::execution;
namespace t = m2g5_test;
namespace {
void expect(std::string_view local, std::string_view child,
            std::string_view parent, std::optional<p::Error> error = {}) {
  auto result = e::check_profile_link(local, child, parent);
  t::require(error ? !result && result.error() == *error : result.has_value());
}
void numeric_boundaries(std::string_view profile) {
  const auto parsed = p::profile::ProfileSummary::parse(profile);
  t::require(parsed.has_value());
  const auto local = t::link(profile, parsed->profile_id);
  // Independent mathematical test data: binary64 maximum finite and exact
  // round-to-infinity midpoint, not outputs of the classifier under test.
  const std::string midpoint =
      "179769313486231580793728971405303415079934132710037826936173778980"
      "444968292764750946649017977587207096330286416692887910946555547851"
      "940402630657488671505820681908902000708383676273854845817711531764"
      "475730270069855571366959622842914819860834936475292719074168444365"
      "510704342711559699508093042880177904174497792";
  const std::string maximum =
      "179769313486231570814527423731704356798070567525844996598917476803157260"
      "780028538760589558632766878171540458953514382464234321326889464182768467"
      "546703537516986049910576551282076245490090389328944075868508455133942304"
      "583236903222948165808559332123348274797826204144723168738177180919299881"
      "250404026184124858368";
  auto below = midpoint;
  below.back() = '1';
  auto above = midpoint;
  above.back() = '3';
  const auto run = [&](const std::string& token, bool finite) {
    const auto input = std::string(local.substr(0, local.size() - 1)) +
                       ",\"unknown\":" + token + "}";
    expect(input, profile, profile,
           finite ? std::optional<p::Error>{} : p::Error::InvalidArtifact);
  };
  for (const std::string sign : {"", "-"}) {
    for (const auto& magnitude : {below, midpoint, above}) {
      const bool finite = magnitude == below;
      run(sign + magnitude, finite);
      run(sign + magnitude.substr(0, 1) + "." + magnitude.substr(1) + "e308",
          finite);
      run(sign + magnitude + "." + std::string(4096, '0'), finite);
      run(sign + magnitude + "." + std::string(4096, '0') + "1", finite);
      run(sign + magnitude + std::string(4096, '0') + "e-4096", finite);
      auto fractional = sign;
      fractional += "0.";
      fractional.append(4096, '0');
      fractional += magnitude;
      fractional += "e4405";
      run(fractional, finite);
    }
    run(sign + maximum, true);
    run(sign + "1.7976931348623157e308", true);  // DBL_MAX decimal roundtrip.
    run(sign + "1e-2147483647", true);
    run(sign + "1e-2147483648", true);
    run(sign + "0e2147483647", true);
    run(sign + "0e2147483648", true);
    run(sign + "1e2147483647", false);
    run(sign + "1e2147483648", false);
  }
}
void local_parsing(std::string_view local, std::string_view profile) {
  const auto extra = [&](std::string_view value) {
    return std::string(local.substr(0, local.size() - 1)) +
           ",\"unknown\":" + std::string(value) + "}";
  };
  for (auto root : {"null", "false", "true", "0", "-0", "\"x\"", "[]", "{}"})
    expect(root, profile, profile, p::Error::BindingMismatch);
  for (auto bad : {"", " ", "{}{}", "[]x", "[1,]", "{\"x\":}", "[01]", "[1e]"})
    expect(bad, profile, profile, p::Error::InvalidArtifact);
  // Values outside integer tags and underflow are valid in unrelated subtrees.
  for (auto number :
       {"18446744073709551616", "-9223372036854775809", "1e-999",
        "-1e-2147483648", "0e2147483648", "1.7976931348623157e308",
        "1.7976931348623158e308", "5e-324", "2e-324"})
    expect(extra(number), profile, profile);
  for (auto number : {"1.7976931348623159e308", "1e309", "1e2147483648", "01",
                      "+1", "1.", "1e", "1e+", "NaN", "Infinity"})
    expect(extra(number), profile, profile, p::Error::InvalidArtifact);
  expect(extra("{\"x\":1e309,\"x\":0}"), profile, profile,
         p::Error::InvalidArtifact);
  expect(extra("{\"x\":{\"a\":1},\"x\":{\"b\":2}}"), profile, profile);
  expect(extra("{\"x\":[1],\"x\":[2]}"), profile, profile);
  expect(extra("\"\\uD83D\\uDE00\\u0000\\/\""), profile, profile);
  expect(extra("\"\\uD800\""), profile, profile, p::Error::InvalidArtifact);
  auto bad_utf8 = extra(std::string("\"\xC0\xAF\"", 4));
  expect(bad_utf8, profile, profile, p::Error::InvalidArtifact);
  const auto hash = t::hash(profile);
  auto prefix =
      "{\"candidate_sha256\":\"bad\",\"candidate_sha256\":" + t::quote(hash) +
      ",\"profile_id\":\"0123456789abcdef0123456789abcdef\"}";
  expect(prefix, profile, profile);
  prefix = std::string(local.substr(0, local.size() - 1)) +
           ",\"candidate_sha256\":[]}";
  expect(prefix, profile, profile, p::Error::BindingMismatch);
  // Decoded aliases and raw substitution at a binding value.
  prefix = "{\"candidate_sha256\":\"bad\",\"candidate_\\u0073ha256\":" +
           t::wrap(t::quote(hash)) +
           ",\"profile_id\":\"0123456789abcdef0123456789abcdef\"}";
  expect(prefix, profile, profile);
  expect(t::wrap(local), profile, profile);
  expect(t::wrap(t::wrap(local)), profile, profile);
  expect(t::wrap("[]"), profile, profile, p::Error::BindingMismatch);
  expect(t::wrap("{}x"), profile, profile, p::Error::InvalidArtifact);
  expect("{\"$serde_json::private::RawValue\":0}", profile, profile,
         p::Error::InvalidArtifact);
  expect(t::wrap(local).substr(0, t::wrap(local).size() - 1) + ",\"x\":0}",
         profile, profile, p::Error::InvalidArtifact);
  expect(extra(t::wrap("[1e309]")), profile, profile,
         p::Error::InvalidArtifact);
  expect(extra("{\"x\":0,\"$serde_json::private::RawValue\":0}"), profile,
         profile);
  // Root binding object already occupies one container; the irrelevant value
  // adds exactly 126 arrays for total direct depth127, 127 for depth128.
  const auto at127 = extra(std::string(126, '[') + "0" + std::string(126, ']'));
  expect(at127, profile, profile);
  expect(extra(std::string(127, '[') + "0" + std::string(127, ']')), profile,
         profile, p::Error::InvalidArtifact);
  expect(t::wrap(at127), profile, profile);  // Fresh embedded budget.
  expect(extra(t::wrap(at127)), profile, profile);
  auto long_local = std::string(local) + std::string(65538 - local.size(), ' ');
  expect(long_local, profile, profile);  // No local product cap.
}
}  // namespace
int main() {
  try {
    const std::string original(m2d_test::v1);
    const auto value = p::profile::ProfileSummary::parse(original);
    t::require(value.has_value());
    const auto local = t::link(original, value->profile_id);
    expect(local, original, original);
    expect("{}", "", original, p::Error::InvalidArtifact);
    expect("{}", original, "", p::Error::InvalidArtifact);
    expect("{}", m2d_test::v2, original, p::Error::InvalidArtifact);
    expect("[1e309]", "", "", p::Error::InvalidArtifact);
    local_parsing(local, original);
    numeric_boundaries(original);
    auto parent = *value;
    parent.lifecycle.child_wall_us = 100;
    expect(local, original, t::serialized(parent));
    parent = *value;
    parent.lifecycle.cleanup.term_attempted = true;
    parent.lifecycle.cleanup.term_result = p::profile::SignalResult::Signalled;
    expect(local, original, t::serialized(parent));
    parent = *value;
    parent.timing.setup.unattributed_launch_us = 11;
    expect(local, original, t::serialized(parent));
    parent.lifecycle.cleanup.term_attempted = true;
    parent.lifecycle.cleanup.term_result = p::profile::SignalResult::Signalled;
    parent.lifecycle.child_wall_us = 100;
    expect(local, original, t::serialized(parent));
    // Valid semantic negative with CORRECT rebound digest: final equality runs.
    auto changed = *value;
    changed.method.beta_zero = !changed.method.beta_zero;
    const auto candidate = t::serialized(changed);
    expect(t::link(candidate, value->profile_id), candidate, original,
           p::Error::BindingMismatch);
    expect(local, candidate, original,
           p::Error::BindingMismatch);  // Stale digest, separate evidence.
    auto formatted = original + "\n";
    expect(local, formatted, original, p::Error::BindingMismatch);
    expect(t::link(formatted, value->profile_id), formatted, original);
    t::require(original == m2d_test::v1);  // Caller bytes unchanged.
    std::cout << "m2g5_profile_link_unit_ok\n";
    return 0;
  } catch (...) {
    std::cerr << "m2g5_profile_link_unit_failure\n";
    return 2;
  }
}
