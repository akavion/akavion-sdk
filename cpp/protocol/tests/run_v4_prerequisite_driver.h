// Additive development operations on the existing separate M2f2 transport.
// Legacy M2a and existing M2f2 operation definitions remain untouched.
#pragma once
#include <array>
#include <memory>

#include "akavion/protocol/run_v4_prerequisites.h"
#include "run_v4_request_driver_common.h"
namespace akavion::protocol::m2f3_test {
inline constexpr std::array<std::string_view, 3> operations{
    "ReasonV4", "prerequisites", "check_request"};
inline std::size_t operation_cap(std::string_view op) {
  if (op == "ReasonV4") return 16385;
  if (op == "prerequisites") return 16 + run_v4::max_request_bytes + 1;
  if (op == "check_request")
    return 8 + 4 + 4097 + run_v4::max_request_bytes + 1;
  return m2f2_test::operation_cap(op);
}
inline std::string prerequisite_reply(
    const std::expected<void, run_v4::ReasonV4>& result) {
  return result ? "ok"
                : "reason\t" + std::string(run_v4::label(result.error()));
}
inline std::string execute(std::string_view op, std::string_view payload) {
  if (std::ranges::find(operations, op) == operations.end())
    return m2f2_test::execute(op, payload);
  if (payload.size() > operation_cap(op)) return "invalid_artifact";
  auto storage = std::make_unique_for_overwrite<char[]>(payload.size());
  std::ranges::copy(payload, storage.get());
  const std::string_view bytes{storage.get(), payload.size()};
  if (op == "ReasonV4") {
    auto value = run_v4::decode_reason_scalar<run_v4::ReasonV4>(bytes);
    storage.reset();
    if (!value) return std::string(error_label(value.error()));
    const auto serialized = run_v4::serialize_value(*value);
    return serialized ? "ok\t" + m2f2_test::hex(*serialized)
                      : "invalid_artifact";
  }
  m2f2_test::Cursor cursor{bytes};
  const auto parse_now = cursor.number(8);
  if (op == "prerequisites") {
    const auto predicate_now = cursor.number(8);
    if (!cursor.okay ||
        bytes.size() - cursor.offset > run_v4::max_request_bytes + 1)
      return "invalid_artifact";
    auto request =
        run_v4::RequestV4::parse(bytes.substr(cursor.offset), parse_now);
    storage.reset();
    if (!request) return std::string(error_label(request.error()));
    return prerequisite_reply(
        run_v4::composed_prerequisites(*request, predicate_now));
  }
  const auto config_bytes = cursor.blob(4097);
  if (!cursor.okay ||
      bytes.size() - cursor.offset > run_v4::max_request_bytes + 1)
    return "invalid_artifact";
  // Raw derived DTO, not validated parse(): invalid supplied declarations must
  // reach the method's own validation. The native 4096/object subset is
  // recorded.
  const auto config = strategy::decode_config_v3(config_bytes);
  if (!config) return "invalid_artifact";
  auto request =
      run_v4::RequestV4::parse(bytes.substr(cursor.offset), parse_now);
  storage.reset();
  if (!request) return std::string(error_label(request.error()));
  const auto result = config->check_request(*request);
  return result ? "ok" : std::string(error_label(result.error()));
}
inline std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab), encoded = frame.substr(tab + 1);
  if (encoded.size() / 2 > operation_cap(op)) return "invalid_artifact";
  const auto payload = m2f2_test::unhex(encoded);
  return payload ? execute(op, *payload) : "invalid_artifact";
}
}  // namespace akavion::protocol::m2f3_test
