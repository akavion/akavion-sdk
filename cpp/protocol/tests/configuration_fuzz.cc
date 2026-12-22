#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/strategy_reference.h"
#include "configuration_mutation.h"
namespace {
using namespace akavion::protocol;
void check(bool okay) {
  if (!okay) std::abort();
}
void config(const auto& value) {
  if (!value) return;
  const auto encoded = run_v4::serialize_value(*value);
  if (!encoded) std::abort();
  // The value writer is unbounded; a typed mutation can grow a nearly capped
  // DTO beyond the decode subset. That is not a parser roundtrip failure.
  if (encoded->size() <= 8192) {
    const auto again = run_v4::decode_value(*encoded);
    check(again && *again == *value);
  }
  if (value->validate()) {
    const auto parsed = run_v4::configuration(*encoded);
    check(parsed && *parsed == *value);
  }
}
template <typename T>
void scalar(std::string_view bytes) {
  const auto value = strategy::decode_scalar<T>(bytes);
  if (!value) return;
  const auto out = strategy::serialize_value(*value);
  if (!out) std::abort();
  const auto again = strategy::decode_scalar<T>(*out);
  check(again && *again == *value);
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    if (size == 0 || size > 8193) return 0;
    const std::string_view bytes{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
    switch (data[0] % 9) {
      case 0:
        config(run_v4::configuration(bytes));
        break;
      case 1:
        config(run_v4::decode_value(bytes));
        break;
      case 2: {
        auto v = strategy::QualifiedStrategyName::parse(bytes);
        if (!v) break;
        const auto copy = *v;
        const auto moved = std::move(*v);
        const auto again =
            strategy::QualifiedStrategyName::parse(moved.display());
        check(copy == moved && again && *again == copy);
        break;
      }
      case 3:
      case 8: {
        const auto v = data[0] % 9 == 8 ? m2e1_test::reference(bytes)
                                        : strategy::decode_reference(bytes);
        if (!v) break;
        const auto out = strategy::serialize_value(*v);
        if (!out) std::abort();
        const auto again = strategy::decode_reference(*out);
        check(again && *again == *v &&
              bool(again->validate()) == bool(v->validate()));
        break;
      }
      case 4:
        scalar<strategy::OnUnavailable>(bytes);
        break;
      case 5:
        scalar<strategy::VersionState>(bytes);
        break;
      case 7:
        config(m2e1_test::mutate(bytes));
        break;
      case 6:
        scalar<strategy::VersionAction>(bytes);
        break;
      default:
        std::abort();
    }
    return 0;
  } catch (...) {
    std::abort();
  }
}
