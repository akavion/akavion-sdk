#pragma once
#include <algorithm>
#include <charconv>
#include <concepts>
#include <glaze/glaze.hpp>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "akavion/runtime/runtime_control.h"

namespace akavion::runtime::detail {
struct StrictOptions : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
inline constexpr auto strict = [] {
  StrictOptions o{};
  o.null_terminated = false;
  o.comments = false;
  o.minified = false;
  o.partial_read = false;
  o.internal = 0;
  return o;
}();
struct WriteOptions : glz::opts {
  bool escape_control_characters = true;
};
inline constexpr WriteOptions write_options{};
inline std::string_view trim(std::string_view b) {
  auto first = b.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  return b.substr(first, b.find_last_not_of(" \t\r\n") - first + 1);
}
// Runtime JSON records inherit serde's per-document depth ceiling, without
// invented byte/field limits. Value-mode preflight has separate RawValue rules.
using Object = std::map<std::string, std::string>;
inline bool bounded(std::string_view b) {
  if (b.empty()) return false;
  std::size_t depth = 0;
  bool string = false, escaped = false;
  for (char c : b) {
    if (string) {
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"')
        string = false;
    } else if (c == '"')
      string = true;
    else if (c == '{' || c == '[') {
      if (++depth > 127) return false;
    } else if (c == '}' || c == ']') {
      if (depth == 0) return false;
      --depth;
    }
  }
  return depth == 0 && !string;
}
[[nodiscard]] bool json_syntax(std::string_view);
[[nodiscard]] bool json_value(std::string_view);
[[nodiscard]] std::string value_schema(std::string_view);
[[nodiscard]] Result<std::string> resolved_value(std::string_view);
[[nodiscard]] Result<Object> value_object(std::string_view);
[[nodiscard]] bool finite_number(std::string_view, double&);
inline Result<Object> object(
    std::string_view b, bool last_key_wins = false,
    std::initializer_list<std::string_view> duplicate_sensitive = {}) {
  b = trim(b);
  if (!bounded(b) || b.front() != '{' || !json_syntax(b))
    return fail("native_facts_invalid");
  std::vector<std::pair<std::string, glz::raw_json>> values;
  if (glz::read<strict>(values, b)) return fail("native_facts_invalid");
  Object out;
  for (auto& [key, raw] : values) {
    if (last_key_wins) {
      out.insert_or_assign(key, raw.str);
      continue;
    }
    if (!out.emplace(key, raw.str).second) {
      if (duplicate_sensitive.size() != 0 &&
          std::ranges::find(duplicate_sensitive, key) ==
              duplicate_sensitive.end())
        out.insert_or_assign(key, raw.str);
      else
        return fail("native_facts_invalid");
    }
  }
  return out;
}
inline bool fields(const Object& o,
                   std::initializer_list<std::string_view> required,
                   std::initializer_list<std::string_view> optional = {}) {
  for (auto key : required)
    if (!o.contains(std::string(key))) return false;
  return std::ranges::all_of(o, [&](const auto& item) {
    return std::ranges::find(required, item.first) != required.end() ||
           std::ranges::find(optional, item.first) != optional.end();
  });
}
template <class T>
bool scalar(std::string_view b, T& value) {
  b = trim(b);
  if constexpr (std::integral<T> && !std::same_as<T, bool>) {
    if (b.empty() || b == "-0") return false;
    const auto [end, err] =
        std::from_chars(b.data(), b.data() + b.size(), value);
    return err == std::errc{} && end == b.data() + b.size();
  } else if constexpr (std::same_as<T, double>)
    return finite_number(b, value);
  else
    return !glz::read<strict>(value, b);
}
template <class T>
bool get(const Object& o, std::string_view key, T& value) {
  auto i = o.find(std::string(key));
  return i != o.end() && scalar(i->second, value);
}
inline std::string quote(std::string_view value) {
  std::string out;
  if (glz::write<write_options>(std::string(value), out))
    throw std::runtime_error("native serialization failed");
  return out;
}
inline std::string schema(std::string_view raw) { return value_schema(raw); }
inline Result<std::vector<std::string>> array(std::string_view raw) {
  raw = trim(raw);
  if (!bounded(raw) || raw.front() != '[' || !json_syntax(raw))
    return fail("native_facts_invalid");
  std::vector<glz::raw_json> elements;
  if (glz::read<strict>(elements, raw)) return fail("native_facts_invalid");
  std::vector<std::string> out;
  out.reserve(elements.size());
  for (const auto& e : elements) out.emplace_back(e.str);
  return out;
}
inline Result<Object> record(std::string_view raw,
                             std::initializer_list<std::string_view> names,
                             std::size_t minimum,
                             bool ignore_unknown_duplicates = false) {
  const auto b = trim(raw);
  if (b.empty() || b.front() != '[')
    return object(raw, false,
                  ignore_unknown_duplicates
                      ? names
                      : std::initializer_list<std::string_view>{});
  auto values = array(raw);
  if (!values || values->size() < minimum || values->size() > names.size())
    return fail("native_facts_invalid");
  Object out;
  auto key = names.begin();
  for (auto& value : *values)
    out.emplace(std::string(*key++), std::move(value));
  return out;
}
template <class T>
bool value_get(const Object& o, std::string_view key, T& value) {
  auto i = o.find(std::string(key));
  if (i == o.end()) return false;
  const auto resolved = resolved_value(i->second);
  return resolved && scalar(*resolved, value);
}
// serde_json::Value reorders all objects, including the nested checked audit.
inline Result<std::string> sorted_value(std::string_view raw) {
  raw = trim(raw);
  if (raw.empty()) return fail("native_facts_invalid");
  if (raw.front() == '{') {
    auto o = object(raw);
    if (!o) return std::unexpected(o.error());
    std::string out = "{";
    for (const auto& [key, value] : *o) {
      auto child = sorted_value(value);
      if (!child) return child;
      if (out.size() > 1) out += ',';
      out += quote(key) + ":" + *child;
    }
    return out + '}';
  }
  if (raw.front() == '[') {
    auto a = array(raw);
    if (!a) return std::unexpected(a.error());
    std::string out = "[";
    for (const auto& value : *a) {
      auto child = sorted_value(value);
      if (!child) return child;
      if (out.size() > 1) out += ',';
      out += *child;
    }
    return out + ']';
  }
  return std::string(
      raw);  // already serialized typed scalar, never unparsed input
}
}  // namespace akavion::runtime::detail
