// Development-only single-operation transport; not a production API.
#pragma once
#include <array>
#include <utility>

#include "akavion/protocol/execution_training.h"
namespace akavion::protocol::m2g4_test {
namespace e = execution;
inline constexpr std::size_t max_prepared = 65538;
inline constexpr std::size_t max_frame = 131200;  // op<=64 + TAB + 2*N + LF
static_assert(2 * max_prepared + 66 <= max_frame);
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
std::string dto(const std::expected<T, Error>& value) {
  if (!value) return std::string(error_label(value.error()));
  const auto bytes = e::serialize_value(*value);
  return bytes ? "ok\t" + hex(*bytes) : std::string(error_label(bytes.error()));
}
inline e::TrainingRecord empty_record() {
  // Synthetic passive DTO; no identity, state or domain validators are called.
  return {};
}
struct Operation {
  std::string_view name;
  std::string_view payload;
};
inline std::string execute(const Operation& operation) {
  const auto op = operation.name, bytes = operation.payload;
  if (bytes.size() > max_prepared) return "helper_invalid";
  if (op == "record_dto") return dto(e::decode_training_record_v2(bytes));
  if (op == "status_dto") return dto(e::decode_training_status(bytes));
  if (op == "record_copy") {
    auto source = e::decode_training_record_v2(bytes);
    if (!source) return std::string(error_label(source.error()));
    auto copied = *source;
    if (copied != *source) return "driver_invariant_failure";
    auto moved = std::move(copied);
    copied = *source;
    moved = std::move(copied);
    if (moved != *source) return "driver_invariant_failure";
    // Moved-from DTO is assigned before access; don't claim Rust borrow safety.
    copied = *source;
    return dto(std::expected<e::TrainingRecord, Error>{std::move(moved)});
  }
  if (op == "status_copy") {
    auto source = e::decode_training_status(bytes);
    if (!source) return std::string(error_label(source.error()));
    const auto copied = *source;
    if (copied != *source) return "driver_invariant_failure";
    return dto(std::expected<e::TrainingStatus, Error>{copied});
  }
  if (op == "record_text") {
    // Structured typed preparation: ASCII field selector TAB raw UTF-8 bytes.
    // This writes directly; it does not use the bounded DTO decoder.
    const auto tab = bytes.find('\t');
    if (tab == std::string_view::npos) return "helper_invalid";
    const auto key = bytes.substr(0, tab), text = bytes.substr(tab + 1);
    // Actual writer validation; sanitized failure maps preparation to helper.
    if (!e::serialize_value(e::NativeBinding{std::string(text), "", ""}))
      return "helper_invalid";
    auto record = empty_record();
    if (key == "schema")
      record.schema = text;
    else if (key == "runtime_version")
      record.runtime_version = text;
    else if (key == "reason")
      record.reason = std::string(text);
    else if (key == "transitive_imports")
      record.transitive_imports = text;
    else if (key == "artifact_sha256")
      record.native.artifact_sha256 = text;
    else if (key == "build_identity")
      record.native.build_identity = text;
    else if (key == "abi")
      record.native.abi = text;
    else
      return "helper_invalid";
    return dto(std::expected<e::TrainingRecord, Error>{std::move(record)});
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
  std::string bytes;
  bytes.reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2) {
    const int a = digit(text[i]), b = digit(text[i + 1]);
    if (a < 0 || b < 0) return "helper_invalid";
    bytes += static_cast<char>(a * 16 + b);
  }
  return execute(Operation{op, bytes});
}
}  // namespace akavion::protocol::m2g4_test
