// Opt-in pure deterministic CPU parser harness. Raw fuzz slices are unpadded.
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "run_v4_request_driver_common.h"
namespace {
using namespace akavion::protocol;
void check(bool value) {
  if (!value) std::abort();
}
void intent(const std::expected<run_v4::IntentV2, Error>& value) {
  if (!value) return;
  const auto bytes = run_v4::serialize_value(*value);
  check(bool(bytes));
  if (bytes->size() <= run::max_intent_bytes) {
    const auto again = run_v4::decode_intent(*bytes);
    check(again && *again == *value &&
          bool(again->validate()) == bool(value->validate()));
  }
}
void packet(const std::expected<run_v4::RequestV4, Error>& value,
            std::uint64_t now) {
  if (!value) return;
  auto copied = *value;
  auto moved = std::move(copied);
  const auto bytes = moved.to_bytes();
  check(bool(bytes));
  const auto again = run_v4::RequestV4::parse(*bytes, now);
  check(again && *again == moved &&
        bool(moved.semantics(strategy::Composition::Baseline)) &&
        bool(moved.semantics(strategy::Composition::ComposedExact)));
}
template <run_v4::RequestScalarEnum T>
void scalar(std::string_view bytes) {
  const auto value = run_v4::decode_request_scalar<T>(bytes);
  if (!value) return;
  const auto text = run_v4::serialize_value(*value);
  check(bool(text));
  const auto again = run_v4::decode_request_scalar<T>(*text);
  check(again && *again == *value);
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    if (size == 0 || size > 131082) return 0;
    const auto mode = data[0] % m2f2_test::operations.size();
    const std::string_view bytes{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
    if (bytes.size() > m2f2_test::operation_cap(m2f2_test::operations[mode]))
      return 0;
    switch (mode) {
      case 0:
        intent(run_v4::IntentV2::parse(bytes));
        break;
      case 1:
        intent(run_v4::decode_intent(bytes));
        break;
      case 2: {
        const auto value = run_v4::decode_costs(bytes);
        if (value) {
          const auto encoded = run_v4::serialize_value(*value);
          check(bool(encoded));
          if (encoded->size() <= run::max_intent_bytes) {
            const auto again = run_v4::decode_costs(*encoded);
            check(again && *again == *value);
          }
        }
        break;
      }
      case 3: {
        m2f2_test::Cursor cursor{bytes};
        const auto now = cursor.number(8);
        if (cursor.okay)
          packet(run_v4::RequestV4::parse(bytes.substr(cursor.offset), now),
                 now);
        break;
      }
      case 4: {
        m2f2_test::Cursor cursor{bytes};
        const auto now = cursor.number(8);
        const auto created = m2f2_test::create(bytes);
        if (created) packet(run_v4::RequestV4::parse(*created, now), now);
        break;
      }
      case 5:
        intent(m2f2_test::mutate(bytes));
        break;
      case 6:
        scalar<run_v4::RequestSchemaV4>(bytes);
        break;
      case 7:
        scalar<run_v4::IntentSchemaV2>(bytes);
        break;
      case 8:
        scalar<run_v4::ForecastModeV4>(bytes);
        break;
      case 9:
        scalar<run::Start>(bytes);
        break;
      case 10:
        scalar<run::CostScope>(bytes);
        break;
      default:
        std::abort();
    }
    return 0;
  } catch (...) {
    std::abort();
  }
}
