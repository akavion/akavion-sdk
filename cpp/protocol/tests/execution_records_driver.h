#pragma once
#include <algorithm>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

#include "akavion/protocol/execution_records.h"
namespace akavion::protocol::m2g2_test {
inline constexpr std::size_t max_frame = 1048576;
inline constexpr std::size_t max_payload = 278558;
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string out;
  for (const auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}
inline std::expected<std::string, Error> unhex(std::string_view text) {
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  if (text.size() % 2 || text.size() / 2 > max_payload ||
      std::ranges::any_of(text, [&](char c) { return digit(c) < 0; }))
    return invalid;
  std::string out;
  out.reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2)
    out += static_cast<char>(digit(text[i]) * 16 + digit(text[i + 1]));
  return out;
}
struct Cursor {
  std::string_view bytes;
  std::size_t offset{};
  bool okay{true};
  std::string_view blob(std::size_t cap) {
    if (!okay || offset > bytes.size() || bytes.size() - offset < 4) {
      okay = false;
      return {};
    }
    std::uint32_t size{};
    for (std::size_t i = 0; i < 4; ++i)
      size |= static_cast<std::uint32_t>(
                  static_cast<unsigned char>(bytes[offset + i]))
              << (8 * i);
    offset += 4;
    if (size > cap || size > bytes.size() - offset) {
      okay = false;
      return {};
    }
    const auto out = bytes.substr(offset, size);
    offset += size;
    return out;
  }
};
template <typename T>
std::expected<std::string, Error> dto(const std::expected<T, Error>& value) {
  if (!value) return std::unexpected(value.error());
  const auto encoded = execution::serialize_value(*value);
  if (!encoded) return std::unexpected(encoded.error());
  return "ok\t" + hex(*encoded);
}
inline std::expected<std::string, Error> execute(std::string_view op,
                                                 std::string_view payload) {
  namespace e = execution;
  if (payload.size() > (op == "arm_check" ? max_payload : 65538))
    return invalid;
  // Exact owned storage is released before every DTO output/getter operation.
  auto storage = std::make_unique_for_overwrite<char[]>(payload.size());
  std::ranges::copy(payload, storage.get());
  const std::string_view bytes{storage.get(), payload.size()};
  if (op == "training_parse" || op == "training_dto" ||
      op == "training_validate") {
    auto value = op == "training_parse" ? e::TrainingRecordV3::parse(bytes)
                                        : e::decode_training_record(bytes);
    storage.reset();
    if (op == "training_validate") {
      if (!value) return "envelope_refusal\tinvalid_artifact";
      if (auto checked = value->validate(); !checked)
        return std::unexpected(checked.error());
    }
    return dto(value);
  }
  if (op == "arm_parse" || op == "arm_dto") {
    auto value = op == "arm_parse" ? e::LiveArmLocalV2::parse(bytes)
                                   : e::decode_live_arm(bytes);
    storage.reset();
    return dto(value);
  }
  if (op == "arm_check") {
    Cursor c{bytes};
    const auto arm = c.blob(65537), worker = c.blob(65537),
               trial = c.blob(65537), native = c.blob(65537),
               profile = c.blob(8193), report = c.blob(8193);
    if (!c.okay || c.offset != bytes.size()) return invalid;
    auto value = e::decode_live_arm(arm);
    auto binding = e::decode_native_binding(native);
    // UTF-8 is a Rust &str preparation requirement, not a new hex predicate.
    // Reuse approved JSON string writer/strict syntax validator through shared
    // native binding serialization without applying native semantic validation.
    e::NativeBinding text_check{std::string(worker), std::string(trial), ""};
    const auto strings = e::serialize_value(text_check);
    if (!value || !binding || !strings)
      return "envelope_refusal\tinvalid_artifact";
    const auto checked = value->check(
        e::LiveArmBindings{worker, trial, *binding, profile, report});
    storage.reset();
    if (!checked) return std::unexpected(checked.error());
    return dto(value);
  }
#define AKAVION_LOCAL_DRIVER(T)                                           \
  if (op == #T) {                                                         \
    auto value = e::decode_execution_record_scalar<e::T>(bytes);          \
    storage.reset();                                                      \
    return dto(value);                                                    \
  }                                                                       \
  if (op == #T "_label") {                                                \
    const auto token_utf8 =                                               \
        e::serialize_value(e::NativeBinding{std::string(bytes), "", ""}); \
    if (!token_utf8) {                                                    \
      storage.reset();                                                    \
      return "envelope_refusal\tinvalid_artifact";                        \
    }                                                                     \
    auto value = e::try_from<e::T>(bytes);                                \
    storage.reset();                                                      \
    return dto(value);                                                    \
  }
  AKAVION_LOCAL_DRIVER(TrainingSchemaV3)
  AKAVION_LOCAL_DRIVER(LiveArmSchemaV2)
  AKAVION_LOCAL_DRIVER(TrainingStatusV3)
  AKAVION_LOCAL_DRIVER(TrainingReasonV3)
  AKAVION_LOCAL_DRIVER(TransitiveImports)
#undef AKAVION_LOCAL_DRIVER
  return invalid;
}
inline std::expected<std::string, Error> reply(std::string_view frame) {
  const auto i = frame.find('\t');
  if (i == std::string_view::npos) return invalid;
  const auto bytes = unhex(frame.substr(i + 1));
  if (!bytes) return invalid;
  return execute(frame.substr(0, i), *bytes);
}
}  // namespace akavion::protocol::m2g2_test
