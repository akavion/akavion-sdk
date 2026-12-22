#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "akavion/protocol/run_v4_live.h"
#include "run_v4_live_mutation.h"
namespace {
using namespace akavion::protocol;
void check(bool value) {
  if (!value) std::abort();
}
template <typename T>
void dto(const std::expected<T, Error>& value) {
  if (!value) return;
  auto encoded = run_v4::serialize_value(*value);
  check(bool(encoded));
  if (encoded->size() <= run_v4::max_live_bytes) {
    auto again = run_v4::decode_value<T>(*encoded);
    check(again && *again == *value);
  }
  if constexpr (requires { value->validate(); }) {
    // Mutation can create owned strings whose serialization exceeds decode cap.
    if (encoded->size() <= run_v4::max_live_bytes) {
      auto again = run_v4::decode_value<T>(*encoded);
      check(again && bool(again->validate()) == bool(value->validate()));
    }
  }
  if constexpr (std::same_as<T, run_v4::LiveV2>) {
    auto artifact = value->to_bytes();
    if (artifact) {
      auto again = run_v4::LiveV2::parse(*artifact);
      check(again && *again == *value);
    }
    if (value->validate() && encoded->size() < run_v4::max_live_bytes)
      check(bool(artifact));
    else
      check(!artifact);
  }
}
template <typename T>
void scalar(std::string_view bytes) {
  auto v = run_v4::decode_scalar<T>(bytes);
  if (!v) return;
  auto out = run_v4::serialize_value(*v);
  check(bool(out));
  auto again = run_v4::decode_scalar<T>(*out);
  check(again && *again == *v);
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    if (size == 0 || size > 8203) return 0;
    // Borrow exact fuzzer bytes; never pad/copy before parser end-safety
    // checks.
    const std::string_view bytes{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
    switch (data[0] % 10) {
      case 0:
        dto(run_v4::LiveV2::parse(bytes));
        break;
      case 1:
        dto(run_v4::decode_value<run_v4::LiveV2>(bytes));
        break;
      case 2:
        dto(run_v4::decode_value<run_v4::ComposedCounters>(bytes));
        break;
      case 3:
        dto(run_v4::decode_value<run_v4::ReasonCounts>(bytes));
        break;
      case 4:
        dto(m2f1_test::mutate(bytes));
        break;
      case 5:
        scalar<run_v4::LiveSchemaV2>(bytes);
        break;
      case 6:
        scalar<run_v4::LiveScopeV2>(bytes);
        break;
      case 7:
        scalar<run_v4::CoverageReason>(bytes);
        break;
      case 8:
        scalar<run::Source>(bytes);
        break;
      case 9:
        scalar<run::Validation>(bytes);
        break;
      default:
        std::abort();
    }
    return 0;
  } catch (...) {
    std::abort();
  }
}
