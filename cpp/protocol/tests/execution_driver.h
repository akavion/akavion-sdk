// Development-only M2g1 driver. No old oracle/driver operation changes.
#pragma once
#include "akavion/protocol/execution.h"
#include "run_v4_admission_driver.h"
namespace akavion::protocol::m2g1_test {
namespace e = execution;
inline constexpr std::size_t max_frame = 1048576;
inline constexpr std::size_t max_payload = 360491;
using m2f4_test::Cursor;
using m2f4_test::hex;
inline std::size_t cap(std::string_view op) {
  if (op == "manifest_v4_check" || op == "manifest_v4_check_fresh")
    return max_payload;
  if (op == "manifest_v4_activation") return 8 + 4 + 65537;
  return 65537;
}
template <typename T>
std::string dto(const std::expected<T, Error>& value) {
  if (!value) return std::string(error_label(value.error()));
  const auto bytes = e::serialize_value(*value);
  if (!bytes) return std::string(error_label(bytes.error()));
  return "ok\t" + hex(*bytes);
}
// Preserve the operation/payload order of the separate development transport.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline std::string check(std::string_view op, std::string_view bytes) {
  Cursor c{bytes};
  const auto now = c.number(8);
  const auto manifest = c.blob(65537);
  if (op == "manifest_v4_activation") {
    if (!c.okay || c.offset != bytes.size()) return "helper_invalid";
    const auto m = e::decode_manifest_v4(manifest);
    if (!m) return "helper_invalid";
    const auto result = m->check_activation(now);
    return result ? "ok" : std::string(error_label(result.error()));
  }
  const auto request = c.blob(131073), response = c.blob(16385),
             local = c.blob(8193), candidate = c.blob(8193),
             entrypoint = c.blob(65537), native = c.blob(65537);
  if (!c.okay || c.offset != bytes.size()) return "helper_invalid";
  const auto m = e::decode_manifest_v4(manifest);
  const auto n = e::decode_native_binding(native);
  // Envelope conversion only. Artifacts are not pre-parsed here.
  if (!m || !n) return "helper_invalid";
  // The writer establishes the Rust &str UTF-8 invariant for this borrowed
  // envelope field, without semantically validating its contents.
  if (!e::serialize_value(e::NativeBinding{std::string(entrypoint), "", ""}))
    return "helper_invalid";
  e::InProcessBindings input{request,   response,   local,
                             candidate, entrypoint, *n};
  auto result =
      op == "manifest_v4_check" ? m->check(input) : m->check_fresh(input, now);
  if (!result) return std::string(error_label(result.error()));
  // Copies out owning plan before all borrowed payload storage is freed.
  auto plan = std::move(*result);
  const auto packet = m2f4_test::packet(plan);
  return packet ? *packet : std::string(error_label(packet.error()));
}
template <e::ScalarEnum T>
inline std::string label_reply(std::string_view bytes) {
  // Match Rust's String::from_utf8 envelope conversion before TryFrom<String>.
  if (!e::serialize_value(e::NativeBinding{std::string(bytes), "", ""}))
    return "helper_invalid";
  return dto(e::scalar_from_label<T>(bytes));
}
inline std::string execute(std::string_view op, std::string_view bytes) {
  if (bytes.size() > cap(op)) return "helper_invalid";
  if (op == "native_dto") return dto(e::decode_native_binding(bytes));
  if (op == "profile_local_v3_dto")
    return dto(e::decode_profile_local_v3(bytes));
  if (op == "profile_local_v3_parse")
    return dto(e::ProductiveProfileBindingV3::parse(bytes));
  if (op == "manifest_v4_dto") return dto(e::decode_manifest_v4(bytes));
  if (op == "manifest_v4_parse")
    return dto(e::ExecutionManifestV4::parse(bytes));
  if (op == "manifest_v4_check" || op == "manifest_v4_check_fresh" ||
      op == "manifest_v4_activation")
    return check(op, bytes);
#define AKAVION_EXECUTION_DRIVER(NAME, TYPE)                   \
  if (op == (NAME)) return dto(e::decode_scalar<TYPE>(bytes)); \
  if (op == NAME "_label") return label_reply<TYPE>(bytes);
  AKAVION_EXECUTION_DRIVER("Launch", e::Launch)
  AKAVION_EXECUTION_DRIVER("LocalProfileStatus", e::LocalProfileStatus)
  AKAVION_EXECUTION_DRIVER("ManifestV4Schema", e::ManifestV4Schema)
  AKAVION_EXECUTION_DRIVER("LocalProfileSchemaV3", e::LocalProfileSchemaV3)
#undef AKAVION_EXECUTION_DRIVER
  return "helper_invalid";
}
inline std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "helper_invalid";
  const auto op = frame.substr(0, tab), text = frame.substr(tab + 1);
  if (text.size() % 2 || text.size() > 2 * cap(op) ||
      text.size() / 2 > max_payload)
    return "helper_invalid";
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  if (std::ranges::any_of(text, [&](char c) { return digit(c) < 0; }))
    return "helper_invalid";
  std::string bytes;
  bytes.reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2)
    bytes += static_cast<char>(digit(text[i]) * 16 + digit(text[i + 1]));
  return execute(op, bytes);
}
}  // namespace akavion::protocol::m2g1_test
