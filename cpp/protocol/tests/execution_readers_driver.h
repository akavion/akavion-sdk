// Development-only bounded single-operation transport.
#pragma once
#include <algorithm>
#include <array>

#include "akavion/protocol/execution_readers.h"
namespace akavion::protocol::m2g3_test {
namespace e = execution;
inline constexpr std::size_t max_prepared = 65538;
inline constexpr std::size_t max_frame = 131200;  // includes op/TAB/LF
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const char byte : bytes) {
    const auto c = static_cast<unsigned char>(byte);
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out;
}
template <typename T>
std::string dto(const std::expected<T, Error>& result) {
  if (!result) return std::string(error_label(result.error()));
  // ADL also finds strategy::serialize_value for reused run::Strategy below
  // through the explicit forwarding branch, since strategy is not its
  // namespace.
  const auto bytes = [&] {
    if constexpr (std::same_as<T, assessment::run::Strategy>)
      return strategy::serialize_value(*result);
    else
      return e::serialize_value(*result);
  }();
  return bytes ? "ok\t" + hex(*bytes) : std::string(error_label(bytes.error()));
}
inline std::string union_reply(const e::LocalTrainingManifest& value) {
  constexpr std::array<std::string_view, 4> names{"historical", "supervised",
                                                  "in_process", "composed"};
  const auto index = value.view().index();
  if (index >= names.size()) return "invalid_artifact";
  const auto bytes = e::serialize_value(value);
  if (!bytes) return std::string(error_label(bytes.error()));
  return "ok\t" + std::string(names[index]) + "\t" + hex(*bytes);
}
template <typename T>
std::string wrap(const std::expected<T, Error>& record) {
  if (!record) return std::string(error_label(record.error()));
  return union_reply(e::LocalTrainingManifest{*record});
}
inline bool utf8(std::string_view text) {
  // Existing writer supplies genuine strict UTF-8 validation, no JSON grammar.
  return e::serialize_value(e::NativeBinding{std::string(text), "", ""})
      .has_value();
}
// Fixed operation/payload transport order, matching the independent Rust
// example. NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline std::string execute(std::string_view op, std::string_view bytes) {
  if (bytes.size() > max_prepared) return "helper_invalid";
  if (op == "historical_v1_dto") return dto(e::decode_historical_v1(bytes));
  if (op == "historical_v1_shape") {
    // No invented HistoricalManifestV1::parse: exercise actual union last
    // branch.
    auto value = e::LocalTrainingManifest::parse(bytes);
    if (!value) return std::string(error_label(value.error()));
    const auto* item = std::get_if<e::HistoricalManifestV1>(&value->view());
    return item ? dto(std::expected<e::HistoricalManifestV1, Error>{*item})
                : "invalid_artifact";
  }
  if (op == "manifest_v2_dto") return dto(e::decode_manifest_v2(bytes));
  if (op == "manifest_v2_parse") return dto(e::ExecutionManifest::parse(bytes));
  if (op == "manifest_v3_dto") return dto(e::decode_manifest_v3(bytes));
  if (op == "manifest_v3_parse")
    return dto(e::ExecutionManifestV3::parse(bytes));
  if (op == "profile_local_v2_dto")
    return dto(e::decode_profile_local_v2(bytes));
  if (op == "profile_local_v2_parse")
    return dto(e::ProductiveProfileBinding::parse(bytes));
  if (op == "manifest_v4_dto") return dto(e::decode_manifest_v4(bytes));
  if (op == "manifest_v4_parse")
    return dto(e::ExecutionManifestV4::parse(bytes));
  if (op == "profile_local_v3_dto")
    return dto(e::decode_profile_local_v3(bytes));
  if (op == "profile_local_v3_parse")
    return dto(e::ProductiveProfileBindingV3::parse(bytes));
  if (op == "native_dto") return dto(e::decode_native_binding(bytes));
  if (op == "wrap_historical") return wrap(e::decode_historical_v1(bytes));
  if (op == "wrap_supervised") return wrap(e::decode_manifest_v2(bytes));
  if (op == "wrap_in_process") return wrap(e::decode_manifest_v3(bytes));
  if (op == "wrap_composed") return wrap(e::decode_manifest_v4(bytes));
  if (op == "manifest_any_parse" || op == "manifest_any_clone") {
    auto value = e::LocalTrainingManifest::parse(bytes);
    if (!value) return std::string(error_label(value.error()));
    if (op == "manifest_any_parse") return union_reply(*value);
    auto copied = *value;
    auto moved = std::move(copied);
    copied = *value;
    moved = std::move(copied);
    auto taken = std::move(moved).take();
    return union_reply(e::LocalTrainingManifest{std::move(taken)});
  }
  if (op == "Fallback")
    return dto(e::decode_historical_scalar<e::Fallback>(bytes));
#define AKAVION_READER_SCALAR(NAME, TYPE)                                 \
  if (op == (NAME)) return dto(e::decode_historical_scalar<TYPE>(bytes)); \
  if (op == NAME "_label") {                                              \
    if (!utf8(bytes)) return "helper_invalid";                            \
    return dto(e::historical_from_label<TYPE>(bytes));                    \
  }
  AKAVION_READER_SCALAR("ManifestV1Schema", e::ManifestV1Schema)
  AKAVION_READER_SCALAR("ManifestV3Schema", e::ManifestV3Schema)
  AKAVION_READER_SCALAR("LocalProfileSchema", e::LocalProfileSchema)
#undef AKAVION_READER_SCALAR
  if (op == "Strategy") return dto(e::decode_run_strategy(bytes));
  if (op == "Strategy_label") {
    if (!utf8(bytes)) return "helper_invalid";
    return dto(e::run_strategy_from_label(bytes));
  }
  return "helper_invalid";
}
inline std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos || tab > 64) return "helper_invalid";
  const auto op = frame.substr(0, tab), text = frame.substr(tab + 1);
  if (text.size() % 2 || text.size() / 2 > max_prepared)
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
}  // namespace akavion::protocol::m2g3_test
