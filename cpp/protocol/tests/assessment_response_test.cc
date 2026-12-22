#include <iostream>
#include <type_traits>

#include "assessment_response_test_support.h"
namespace p = akavion::protocol;
namespace a = p::assessment;
namespace t = p::assessment_response_test;
int main(int argc, char** argv) {
  try {
    t::require(argc == 2);
    auto fixture = t::golden(argv[1]);
    constexpr std::uint64_t now = 1800000000;
    static_assert(!std::is_default_constructible_v<a::Advice>);
    static_assert(
        !std::is_constructible_v<a::Advice, a::Response,
                                 std::optional<a::measurement::Measurement>>);
    auto value = a::check_response(fixture.request, fixture.response, now);
    t::require(value.has_value());
    auto expected = a::decode_response_value<a::Response>(fixture.response);
    t::require(expected && value->response() == *expected &&
               !value->measurement());
    const auto timed_dir =
        std::string(argv[1]) + "/cpp/protocol/tests/fixtures/m2h3/";
    auto timed = a::check_response(
        t::load(timed_dir + "request-with-timing.synthetic.v1.json"),
        t::load(timed_dir + "response-with-timing.synthetic.v1.json"), now);
    t::require(timed.has_value());
    const auto* observation = std::get_if<a::AbsoluteTiming::Observed>(
        &timed->response().candidates.rescore_fusion.absolute_timing.value);
    t::require(observation && observation->saving_lower_median_ns == 200 &&
               observation->worst_saving_ns == 50);
    // Custody survives destruction/mutation of every input, the original
    // checked object, and the untrusted DTO from which the expected result was
    // made.
    auto copy = *value;
    value = std::unexpected(p::Error::InvalidArtifact);
    fixture.request.clear();
    fixture.response.clear();
    const auto snapshot = *expected;
    expected->request_id = "mutated";
    t::require(copy.response() == snapshot);
    auto moved = std::move(copy);
    t::require(moved.response() == snapshot);
    auto raw = a::serialize_response_value(snapshot);
    auto canonical = snapshot.to_bytes();
    t::require(raw && canonical && *canonical == *raw + "\n");
    auto numeric =
        a::decode_response_value<a::Decimal>("\"18446744073709551615\"");
    t::require(numeric && numeric->value() == UINT64_MAX);
    for (const auto s :
         {"\"01\"", "\"18446744073709551616\"", "\"+1\"", "1", "null"})
      t::require(!a::decode_response_value<a::Decimal>(s));
    auto forged = snapshot;
    // Deliberate forged fixed-underlying enum exercises fail-closed writing.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged.schema = static_cast<a::ResponseSchema>(255);
    t::require(!forged.to_bytes() && !a::serialize_response_value(forged));
    // Public default unit variants remain untrusted. Forged C++ enum members
    // cannot create serializable claim tokens or checked Advice.
    forged = snapshot;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged.contract.policy = static_cast<a::PolicyScope>(255);
    t::require(!forged.to_bytes());
    t::require(!a::check_response("{}", "{}", now));
    auto timing = a::decode_response_value<a::AbsoluteTiming>(
        "{\"kind\":\"observed\",\"pairs\":18446744073709551615,\"window_"
        "steps\":0,\"baseline_lower_median_ns\":0,\"candidate_lower_median_"
        "ns\":18446744073709551615,\"saving_lower_median_ns\":-"
        "9223372036854775808,\"worst_saving_ns\":9223372036854775807}");
    t::require(timing.has_value());
    const auto screen = a::measurement::Screen{};
    bool invalid_bundle = false;
    try {
      // Deliberate forged input has no Rust enumerator counterpart.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      (void)screen.slot(static_cast<a::measurement::Bundle>(255));
    } catch (const std::invalid_argument&) {
      invalid_bundle = true;
    }
    t::require(invalid_bundle);
    std::cout << "assessment response custody, canonical bytes, integer "
                 "extrema and fail-closed DTOs passed\n";
  } catch (...) {
    std::cerr << "assessment_response_test_failure\n";
    return 2;
  }
}
