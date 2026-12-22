// Pure deterministic typed-API hook. No campaign is authorized by this file.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "run_v4_prerequisite_driver.h"
namespace {
using namespace akavion::protocol;
void check(bool value) {
  if (!value) std::abort();
}
void predicate(const run_v4::RequestV4& request, std::uint64_t now) {
  const auto before = request.to_bytes();
  const auto result = run_v4::composed_prerequisites(request, now);
  // now is truly unused, rather than reused as evidence freshness authority.
  check(result == run_v4::composed_prerequisites(request, 0));
  check(result == run_v4::composed_prerequisites(
                      request, std::numeric_limits<std::uint64_t>::max()));
  check(before && request.to_bytes() == before);
  if (!result) check(!run_v4::label(result.error()).empty());
  auto copy = request;
  auto moved = std::move(copy);
  check(run_v4::composed_prerequisites(moved, now) == result);
}
}  // namespace
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    if (!size || size > 135183) return 0;
    const auto op =
        m2f3_test::operations[data[0] % m2f3_test::operations.size()];
    const std::string_view bytes{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
    if (bytes.size() > m2f3_test::operation_cap(op)) return 0;
    if (op == "ReasonV4") {
      const auto reason = run_v4::decode_reason_scalar<run_v4::ReasonV4>(bytes);
      if (reason) {
        const auto text = run_v4::serialize_value(*reason);
        check(text &&
              run_v4::decode_reason_scalar<run_v4::ReasonV4>(*text) == reason);
        check(run_v4::reason_from_label(run_v4::label(*reason)) == reason);
      }
      return 0;
    }
    m2f2_test::Cursor cursor{bytes};
    const auto parse_now = cursor.number(8);
    if (op == "prerequisites") {
      const auto now = cursor.number(8);
      if (!cursor.okay ||
          bytes.size() - cursor.offset > run_v4::max_request_bytes + 1)
        return 0;
      const auto request =
          run_v4::RequestV4::parse(bytes.substr(cursor.offset), parse_now);
      if (request) predicate(*request, now);
    } else {
      const auto config_bytes = cursor.blob(4097);
      if (!cursor.okay ||
          bytes.size() - cursor.offset > run_v4::max_request_bytes + 1)
        return 0;
      const auto config = strategy::decode_config_v3(config_bytes);
      const auto request =
          run_v4::RequestV4::parse(bytes.substr(cursor.offset), parse_now);
      if (config && request) {
        // Independent ownership is the invariant under test, not an alias.
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
        const auto before = *config;
        const auto result = config->check_request(*request);
        check(before == *config && result == before.check_request(*request));
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
        const auto copy = *request;
        check(result == config->check_request(copy));
        predicate(*request, request->created_at());
      }
    }
    return 0;
  } catch (...) {
    std::abort();
  }
}
