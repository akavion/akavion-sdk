// Standard allocator tests; R citations and full finite plan in proposed
// receipt.
#include <iostream>
#include <limits>
#include <type_traits>

#include "run_intent_test_support.h"
namespace p = akavion::protocol;
namespace t = p::m2h1_test;
namespace r = p::run;
template <typename T>
concept HasValidate = requires(T value) { value.validate(); };
template <typename T>
concept HasBytes = requires(T value) { value.to_bytes(); };
static_assert(!HasValidate<r::Pair> && !HasValidate<r::Costs>);
static_assert(!HasBytes<r::Pair> && !HasBytes<r::Intent>);
static_assert(std::is_copy_constructible_v<r::Live> &&
              std::is_nothrow_move_constructible_v<r::Live>);
static_assert(std::is_copy_assignable_v<r::Intent> &&
              std::is_nothrow_move_assignable_v<r::Intent>);
int main() {
  try {
    using t::require;
    // R run.rs:196-234: false completeness/equality, slower candidate,
    // test_scaffold, zero fusion and nonzero fallback are intrinsically valid.
    auto live = t::live();
    require(live.validate().has_value());
    auto bytes = live.to_bytes();
    require(bytes.has_value() && bytes->back() == '\n');
    const auto raw = r::serialize_value(live);
    require(raw.has_value() && *bytes == *raw + "\n");
    require(r::Live::parse(*bytes) == std::expected<r::Live, p::Error>{live});
    require(r::decode_value<r::Live>(*raw) ==
            std::expected<r::Live, p::Error>{live});
    for (const std::size_t count : {0U, 2U, 3U, 8U, 9U}) {
      auto value = t::live(count);
      auto serialized = r::serialize_value(value);
      require(serialized.has_value());
      require(r::decode_value<r::Live>(*serialized) ==
              std::expected<r::Live, p::Error>{value});
      require(value.validate().has_value() == (count >= 3 && count <= 8));
    }
    r::Intent intent;
    const auto no_evidence = r::serialize_value(intent);
    require(no_evidence.has_value() &&
            *no_evidence ==
                "{\"start\":\"fresh_only_no_resume\",\"forecast\":\"none\","
                "\"live\":null,\"costs\":null}");
    require(r::Intent::parse(*no_evidence).has_value());
    intent.costs =
        t::costs();  // R: costs allowed without live/ack/positive totals.
    require(intent.validate().has_value());
    intent.live = live;
    auto embedded = r::serialize_value(intent);
    require(embedded.has_value());
    const auto at = embedded->find("\"live\":{");
    require(at != std::string::npos);
    embedded->insert(at + 8, 8193, ' ');
    require(embedded->size() <= r::max_intent_bytes);
    require(r::Intent::parse(*embedded).has_value());
    require(!r::Live::parse("{" + std::string(8193, ' ') + raw->substr(1)));
    auto padded = *raw;
    padded.resize(r::max_live_bytes, ' ');
    require(r::Live::parse(padded).has_value());
    padded += ' ';
    require(!r::Live::parse(padded));
    padded = *no_evidence;
    padded.resize(r::max_intent_bytes, ' ');
    require(r::Intent::parse(padded).has_value());
    padded += ' ';
    require(!r::Intent::parse(padded));
    padded = *raw;
    padded.resize(r::max_serde_helper_bytes, ' ');
    require(r::decode_value<r::Live>(padded).has_value());
    padded += ' ';
    require(!r::decode_value<r::Live>(padded));
    auto invalid = t::live();
    invalid.pairs[0].baseline_ns = std::numeric_limits<std::uint64_t>::max();
    require(!invalid.validate());
    require(r::serialize_value(invalid).has_value());  // raw is not validator
    require(!r::decode_value<r::Pair>(
        "[\"baseline_first\",1,2,0,0,false,false,0,0,1]"));
    require(
        !r::Intent::parse("{\"start\":\"fresh_only_no_resume\",\"forecast\":"
                          "\"none\",\"live\":null}"));
    require(!r::decode_scalar<r::ForecastMode>("{\"none\":null}"));
    require(r::try_from<r::ForecastMode>("none") == r::ForecastMode::None);
    require(!r::try_from<r::ForecastMode>("None"));
    // Native-only representability refusal has no safe Rust DTO counterpart.
    invalid = live;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    invalid.source = static_cast<r::Source>(255);
    require(!invalid.validate() && !r::serialize_value(invalid));
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    require(!r::serialize_value(static_cast<r::ForecastMode>(255)));
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    require(!r::serialize_value(static_cast<r::LiveSchema>(255)));
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    require(!r::serialize_value(static_cast<r::LiveScope>(255)));
    auto forged_pair = t::pair();
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged_pair.order = static_cast<p::qualification::PairOrder>(255);
    require(!r::serialize_value(forged_pair));
    auto forged_costs = r::Intent{};
    forged_costs.costs = t::costs();
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    forged_costs.costs->scope = static_cast<r::CostScope>(255);
    require(!forged_costs.validate() && !r::serialize_value(forged_costs));
    invalid = live;
    invalid.trial_id.assign(1, static_cast<char>(0xff));
    require(!invalid.validate() && !r::serialize_value(invalid));
    auto copy = live;
    copy.trial_id[0] = 'd';
    require(live.trial_id[0] == 'a');
    auto moved = std::move(copy);
    copy = live;  // no moved-from getters assumed
    require(copy == live && moved != live);
    std::cout << "m2h1_run_intent_units_ok\n";
  } catch (...) {
    std::cerr << "m2h1_run_intent_unit_failure\n";
    return 2;
  }
}
