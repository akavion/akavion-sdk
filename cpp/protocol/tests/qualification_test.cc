#include "akavion/protocol/qualification.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include "qualification_fixture.h"
namespace {
using namespace akavion::protocol::qualification;
int failures = 0;
void check(bool okay, const char* message) {
  if (!okay) {
    std::cerr << message << '\n';
    ++failures;
  }
}
}  // namespace
int main() {
  try {
    static_assert(!std::is_default_constructible_v<BoundTiming>);
    static_assert(
        !std::is_constructible_v<BoundTiming, Summary, TimingEvidence>);
    static_assert(
        std::is_same_v<decltype(std::declval<const BoundTiming&>().summary()),
                       const Summary&>);
    auto c = Contract::parse(m2d2_test::contract);
    auto s = Summary::parse(m2d2_test::summary);
    auto t = decode_value<TimingEvidence>(m2d2_test::timing);
    check(c && s && t, "independent synthetic records parse");
    if (!c || !s || !t) return 1;
    check(serialize_value(*c) == m2d2_test::contract,
          "handwritten contract compact bytes");
    check(serialize_value(*s) == m2d2_test::summary,
          "historical summary compact bytes");
    check(serialize_value(*t) == m2d2_test::timing,
          "handwritten timing compact bytes");
    auto projected = serialize_value(public_contract(*c));
    check(
        projected && projected->find("max_private_bytes") == std::string::npos,
        "projection omits only private byte limit");
    Contract direct = *c;
    direct.warmup_steps = 0;
    check(!direct.validate() && serialize_value(direct).has_value(),
          "DTO writer independent of semantic validity");
    Summary direct_s = *s;
    direct_s.created_at = 1'000'000'000'000'000'000ULL;
    check(direct_s.validate().has_value(),
          "summary has no assessment ceiling/freshness");
    direct_s.created_at++;
    check(!direct_s.validate(), "summary recursive integer ceiling");
    direct_s = *s;
    if (!direct_s.candidate) return 1;
    direct_s.candidate.value().a.params_e12 = 1001;
    check(direct_s.validate().has_value(), "display bound +2");
    direct_s.candidate.value().a.params_e12 = 1002;
    check(!direct_s.validate(), "display bound +3 refuses");
    direct_s = *s;
    direct_s.contract.numerics.method = Method::NativeFloor;
    if (!direct_s.controls || !direct_s.candidate) return 1;
    direct_s.controls.value().reference_bitwise = false;
    direct_s.controls.value().reference_frozen_and_buffers_equal = false;
    direct_s.controls.value().repeat_bitwise = false;
    direct_s.candidate.value().repeatable = false;
    check(direct_s.validate().has_value(),
          "native floor reference/repeat exceptions");
    direct_s = *s;
    direct_s.device = {
        akavion::protocol::profile::DeviceKind::Cuda,
        akavion::protocol::profile::CudaModel::L4, 1024,
        akavion::protocol::profile::PhysicalIdentity::NotObserved};
    direct_s.timing.fence = Fence::CudaWindowBoundaries;
    check(direct_s.validate().has_value(),
          "qualification CUDA cap differs from profile");
    direct_s.device.visible_devices++;
    check(!direct_s.validate(), "qualification CUDA cap+1");
    check(positive(Verdict::BitwiseEqual) &&
              positive(Verdict::WithinDeclaredBound) &&
              !positive(Verdict::ControlsValid),
          "only two positive verdicts");
    check(
        weight_sync_for_engine(std::nullopt) ==
                WeightSync::PeftMergeUnmergeMirrorOnlyNoEngineSync &&
            weight_sync_for_engine(
                akavion::protocol::profile::EngineWeightSync::PeftOutOfPlace) ==
                WeightSync::PeftOutOfPlaceMirrorOnlyNoEngineSync,
        "exact engine mapping");
    check(pair_saving_ppm(3, 4, 1) == -333334, "negative rational floor");
    check(pair_saving_ppm(1, 1'000'001, 1) == -1'000'000'000'000LL &&
              !pair_saving_ppm(1, 1'000'002, 1),
          "ppm lower bound inclusive");
    check(pair_saving_ppm(1, 1, 86401) == 0 &&
              !pair_saving_ppm(1, 1, 18'446'744'074ULL),
          "pure helper deadline distinction and overflow");
    check(
        pair_saving_ppm(18'446'744'073'000'000'000ULL,
                        18'446'744'073'000'000'000ULL, 18'446'744'073ULL) == 0,
        "all-u64 wide arithmetic");
    check(!pair_saving_ppm(0, 1, 1) && !pair_saving_ppm(1, 0, 1) &&
              !pair_saving_ppm(1, 1, 0),
          "zero duration/deadline");
    auto original = std::string(m2d2_test::summary);
    auto bound = parse_bound(m2d2_test::timing, original);
    check(bound && bound->pairs().size() == 3 && bound->deadline_seconds() == 1,
          "exact byte bound ordered pairs");
    original.assign("destroy input buffer");
    if (bound) {
      auto copy = *bound;
      auto moved = std::move(*bound);
      check(copy.summary() == moved.summary() &&
                copy.pairs()[1].order == PairOrder::CandidateFirst &&
                moved.pairs()[0].baseline_ns == 100,
            "bound owns state across caller destruction/copy/move");
    }
    check(!parse_bound(m2d2_test::timing,
                       std::string(" ") + std::string(m2d2_test::summary)),
          "equivalent whitespace requires rebinding");
    auto bad_t = *t;
    bad_t.pairs.p7 = bad_t.pairs.p0;
    const auto bytes = serialize_value(bad_t);
    check(bytes && !parse_bound(*bytes, m2d2_test::summary),
          "unused timing slot required null");
    // Forging fixed-underlying C++ enum representations is possible; check the
    // new trust boundary instead of claiming Rust's closed-enum static
    // guarantee. NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    direct.schema = static_cast<ContractSchema>(255);
    check(!direct.validate() && !serialize_value(direct),
          "forged enum fails closed");
    return failures ? 1 : 0;
  } catch (...) {
    std::cerr << "m2d_qualification_test_failure\n";
    return 1;
  }
}
