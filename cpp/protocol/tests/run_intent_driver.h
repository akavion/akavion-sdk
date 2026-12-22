// Finite development transport only. No product limits or authorization.
#pragma once
#include <utility>

#include "../src/run_intent_json.h"
#include "run_intent_test_support.h"
namespace akavion::protocol::m2h1_test {
inline constexpr std::size_t max_prepared = 65538;
inline constexpr std::size_t max_frame = 131200;
static_assert(2 * max_prepared + 66 <= max_frame);
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);  // only finite transport replies
  for (const char b : bytes) {
    const auto c = static_cast<unsigned char>(b);
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out;
}
template <typename T>
std::string dto(const std::expected<T, Error>& value) {
  if (!value) return std::string(error_label(value.error()));
  const auto out = r::serialize_value(*value);
  return out ? "ok\t" + hex(*out) : std::string(error_label(out.error()));
}
inline std::string checked(const std::expected<void, Error>& value) {
  return value ? "ok" : std::string(error_label(value.error()));
}
struct Operation {
  std::string_view action;
  std::string_view payload;
};
template <typename T>
std::string prepared(const std::expected<T, Error>& value) {
  return value ? dto(value) : "helper_invalid";
}
template <r::IntentDto T>
std::string record(const Operation& input) {
  const auto& [action, bytes] = input;
  auto value = r::decode_value<T>(bytes);
  if (!value) return std::string(error_label(value.error()));
  if (action == "raw" || action == "strict") return dto(value);
  if (action == "copy") {
    auto copied = *value;
    if (copied != *value) return "driver_invariant_failure";
    auto moved = std::move(copied);
    copied = *value;
    moved = std::move(copied);
    if (moved != *value) return "driver_invariant_failure";
    return dto(std::expected<T, Error>{std::move(moved)});
  }
  if constexpr (!std::same_as<T, r::Pair>) {
    if (action == "validate") return checked(value->validate());
    if (action == "parse") return dto(T::parse(bytes));
  }
  if constexpr (std::same_as<T, r::Live>) {
    if (action == "bytes") {
      const auto out = value->to_bytes();
      return out ? "ok\t" + hex(*out) : std::string(error_label(out.error()));
    }
  }
  return "helper_invalid";
}
template <r::IntentScalar T>
std::string scalar(const Operation& input) {
  const auto& [action, bytes] = input;
  if (action == "raw") return dto(r::decode_scalar<T>(bytes));
  if (action == "try") {
    if (!m2h1::detail::utf8(bytes)) return "helper_invalid";
    return dto(r::try_from<T>(bytes));
  }
  return "helper_invalid";
}
inline std::string execute(const Operation& input) {
  const auto& [op, bytes] = input;
  if (bytes.size() > max_prepared) return "helper_invalid";
  if (op == "typed_pair") return prepared(typed_pair(bytes));
  if (op == "typed_live") return prepared(typed_live(bytes));
  if (op == "typed_intent") return prepared(typed_intent(bytes));
  const auto split = op.rfind('_');
  if (split == std::string_view::npos) return "helper_invalid";
  const auto name = op.substr(0, split), action = op.substr(split + 1);
  if (name == "pair") return record<r::Pair>({action, bytes});
  if (name == "live") return record<r::Live>({action, bytes});
  if (name == "intent") return record<r::Intent>({action, bytes});
#define AKAVION_SCALAR(NAME, TYPE) \
  if (name == (NAME)) return scalar<r::TYPE>({action, bytes});
  AKAVION_SCALAR("forecast", ForecastMode)
  AKAVION_SCALAR("live_schema", LiveSchema)
  AKAVION_SCALAR("live_scope", LiveScope)
  AKAVION_SCALAR("start", Start)
  AKAVION_SCALAR("cost_scope", CostScope)
  AKAVION_SCALAR("source", Source)
  AKAVION_SCALAR("validation", Validation)
#undef AKAVION_SCALAR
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
  return execute({op, bytes});
}
}  // namespace akavion::protocol::m2h1_test
