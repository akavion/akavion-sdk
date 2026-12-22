// Private bounded flat token custody. No recursive DOM or destructor chain.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <glaze/glaze.hpp>
#include <limits>
#include <span>
#include <type_traits>

#include "telemetry_metadata.h"
namespace akavion::protocol::telemetry::detail {
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
enum class Shape : std::uint8_t {
  Object,
  Array,
  String,
  Number,
  Null,
  Boolean
};
struct Node {
  Shape shape;
  std::size_t begin, end;
  std::string text;
  std::vector<std::size_t> children;
  std::vector<std::string> keys;
};
struct Document {
  std::string_view bytes;
  std::vector<Node> nodes;
  [[nodiscard]] static std::expected<Document, Error> parse(std::string_view,
                                                            std::size_t cap);
  std::string_view raw(std::size_t i) const {
    const auto& n = nodes.at(i);
    return bytes.substr(n.begin, n.end - n.begin);
  }
};
[[nodiscard]] bool utf8(std::string_view);
[[nodiscard]] bool quote(std::string&, std::string_view);
template <typename T>
struct Optional : std::false_type {};
template <typename T>
struct Optional<std::optional<T>> : std::true_type {};
template <typename T>
struct Sequence : std::false_type {};
template <typename T>
struct Sequence<std::vector<T>> : std::true_type {};
template <typename T>
struct Map : std::false_type {};
template <typename K, typename V>
struct Map<std::map<K, V>> : std::true_type {};
template <typename T>
concept IsRecord = requires { Record<T>::fields; };
template <typename T>
std::expected<T, Error> read(const Document&, std::size_t, bool);
template <typename T>
bool write(std::string&, const T&);
template <typename T>
std::expected<T, Error> read(const Document& doc, std::size_t index,
                             bool objects) {
  const auto& n = doc.nodes.at(index);
  if constexpr (IsRecord<T>) {
    constexpr auto fields = Record<T>::fields;
    constexpr auto count = std::tuple_size_v<decltype(fields)>;
    if (n.shape != Shape::Object && (objects || n.shape != Shape::Array))
      return invalid;
    if (n.children.size() != count) return invalid;
    auto storage = std::apply(
        [](const auto&... f) {
          return std::tuple<std::optional<std::remove_cvref_t<
              decltype(std::declval<T>().*(f.member))>>...>{};
        },
        fields);
    bool okay = true;
    for (std::size_t i = 0; i < n.children.size(); ++i) {
      bool found = false;
      std::size_t j = 0;
      std::apply(
          [&](auto&... slots) {
            std::apply(
                [&](const auto&... f) {
                  (
                      [&] {
                        if ((n.shape == Shape::Array && i == j) ||
                            (n.shape == Shape::Object && n.keys[i] == f.key)) {
                          found = true;
                          using V = typename std::remove_cvref_t<
                              decltype(slots)>::value_type;
                          if (slots) {
                            okay = false;
                          } else {
                            auto value = read<V>(doc, n.children[i], objects);
                            if (value)
                              slots = std::move(*value);
                            else
                              okay = false;
                          }
                        }
                        ++j;
                      }(),
                      ...);
                },
                fields);
          },
          storage);
      if (!found || !okay) return invalid;
    }
    return std::apply(
        [](auto&... slots) -> std::expected<T, Error> {
          if (!(slots.has_value() && ...)) return invalid;
          return T{std::move(*slots)...};
        },
        storage);
  } else if constexpr (Optional<T>::value) {
    if (n.shape == Shape::Null) return T{};
    auto v = read<typename T::value_type>(doc, index, objects);
    if (!v) return invalid;
    return T{std::move(*v)};
  } else if constexpr (Sequence<T>::value) {
    if (n.shape != Shape::Array) return invalid;
    T values;
    values.reserve(n.children.size());
    for (auto child : n.children) {
      auto v = read<typename T::value_type>(doc, child, objects);
      if (!v) return invalid;
      values.push_back(std::move(*v));
    }
    return values;
  } else if constexpr (Map<T>::value) {
    if (n.shape != Shape::Object) return invalid;
    T values;
    for (std::size_t i = 0; i < n.children.size(); ++i) {
      using K = typename T::key_type;
      std::optional<K> key;
      for (auto v : Enum<K>::values)
        if (n.keys[i] == label(v)) key = v;
      if (!key || values.contains(*key)) return invalid;
      auto value = read<typename T::mapped_type>(doc, n.children[i], objects);
      if (!value) return invalid;
      values.emplace(*key, std::move(*value));
    }
    return values;
  } else if constexpr (std::is_enum_v<T>) {
    if (n.shape != Shape::String) return invalid;
    for (auto v : Enum<T>::values)
      if (n.text == label(v)) return v;
    return invalid;
  } else if constexpr (std::same_as<T, UuidV4> || std::same_as<T, MetricId> ||
                       std::same_as<T, GpuKey>) {
    if (n.shape != Shape::String) return invalid;
    return T::parse(n.text);
  } else if constexpr (std::same_as<T, NonZeroCount>) {
    auto v = read<std::uint64_t>(doc, index, objects);
    if (!v) return invalid;
    return NonZeroCount::create(*v);
  } else if constexpr (std::same_as<T, FiniteMetric>) {
    if (n.shape != Shape::Number) return invalid;
    return FiniteMetric::parse(doc.raw(index));
  } else if constexpr (std::same_as<T, MetricValue>) {
    if (n.shape == Shape::Number) {
      auto v = read<FiniteMetric>(doc, index, objects);
      if (!v) return invalid;
      return MetricValue{*v};
    }
    // serde untagged struct variants admit map content only, unlike a
    // standalone derived record which also supports positional sequences.
    if (n.shape != Shape::Object) return invalid;
    auto v = read<TaggedMetric>(doc, index, objects);
    if (!v) return invalid;
    return MetricValue{*v};
  } else if constexpr (std::same_as<T, std::string>) {
    if (n.shape != Shape::String) return invalid;
    return n.text;
  } else if constexpr (std::same_as<T, bool>) {
    if (n.shape != Shape::Boolean) return invalid;
    return doc.raw(index) == "true";
  } else {
    static_assert(std::is_unsigned_v<T>);
    if (n.shape != Shape::Number) return invalid;
    const auto raw = doc.raw(index);
    if (raw.empty() ||
        !std::ranges::all_of(raw, [](char c) { return c >= '0' && c <= '9'; }))
      return invalid;
    T value{};
    auto parsed = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != raw.data() + raw.size())
      return invalid;
    return value;
  }
}
template <typename T>
bool write(std::string& out, const T& value) {
  if constexpr (IsRecord<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... f) {
          (
              [&] {
                if (!first) out += ',';
                first = false;
                okay = quote(out, f.key) && okay;
                out += ':';
                okay = write(out, value.*(f.member)) && okay;
              }(),
              ...);
        },
        Record<T>::fields);
    out += '}';
    return okay;
  } else if constexpr (Optional<T>::value) {
    if (value) return write(out, *value);
    out += "null";
    return true;
  } else if constexpr (Sequence<T>::value) {
    out += '[';
    bool first = true;
    for (const auto& v : value) {
      if (!first) out += ',';
      first = false;
      if (!write(out, v)) return false;
    }
    out += ']';
    return true;
  } else if constexpr (Map<T>::value) {
    out += '{';
    bool first = true;
    for (const auto& [k, v] : value) {
      if (!first) out += ',';
      first = false;
      if (!write(out, k)) return false;
      out += ':';
      if (!write(out, v)) return false;
    }
    out += '}';
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    auto name = label(value);
    return !name.empty() && quote(out, name);
  } else if constexpr (std::same_as<T, UuidV4> || std::same_as<T, MetricId> ||
                       std::same_as<T, GpuKey>) {
    return quote(out, value.as_str());
  } else if constexpr (std::same_as<T, NonZeroCount>) {
    return write(out, value.get());
  } else if constexpr (std::same_as<T, FiniteMetric>) {
    auto json = value.json();
    if (!json) return false;
    out += *json;
    return true;
  } else if constexpr (std::same_as<T, MetricValue> ||
                       std::same_as<T, EventBody>) {
    return std::visit([&](const auto& v) { return write(out, v); }, value);
  } else if constexpr (std::same_as<T, std::string>) {
    return quote(out, value);
  } else if constexpr (std::same_as<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else if constexpr (std::same_as<T, RunEvent>) {
    out += "{\"schema\":";
    if (!write(out, value.schema)) return false;
    out += ",\"run_id\":";
    if (!write(out, value.run_id)) return false;
    out += ",\"emitter_id\":";
    if (!write(out, value.emitter_id)) return false;
    out += ",\"seq\":";
    if (!write(out, value.seq)) return false;
    out += ",\"kind\":";
    if (!write(out, kind(value.body))) return false;
    out += ",\"utc_ns\":";
    if (!write(out, value.utc_ns)) return false;
    out += ",\"mono_ns\":";
    if (!write(out, value.mono_ns)) return false;
    out += ",\"consent_version\":";
    if (!write(out, value.consent_version)) return false;
    out += ",\"body\":";
    if (!write(out, value.body)) return false;
    out += '}';
    return true;
  } else if constexpr (std::same_as<T, EventBatch>) {
    out += "{\"schema\":";
    if (!write(out, value.schema)) return false;
    out += ",\"records\":";
    if (!write(out, value.records)) return false;
    out += '}';
    return true;
  } else {
    static_assert(std::is_integral_v<T>);
    std::array<char, 21> buf{};
    auto result = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    if (result.ec != std::errc{}) return false;
    out.append(buf.data(), static_cast<std::size_t>(result.ptr - buf.data()));
    return true;
  }
}
// Reject enum values that C++ casts can forge outside Rust's inhabited domain.
// This check does not serialize or reinterpret mutable DTOs as authority.
template <typename T>
bool enums_valid(const T& value) {
  if constexpr (IsRecord<T>)
    return std::apply(
        [&](const auto&... f) {
          return (enums_valid(value.*(f.member)) && ...);
        },
        Record<T>::fields);
  else if constexpr (Optional<T>::value)
    return !value || enums_valid(*value);
  else if constexpr (Sequence<T>::value)
    return std::ranges::all_of(value,
                               [](const auto& v) { return enums_valid(v); });
  else if constexpr (Map<T>::value)
    return std::ranges::all_of(value, [](const auto& p) {
      return enums_valid(p.first) && enums_valid(p.second);
    });
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else if constexpr (std::same_as<T, MetricValue> || std::same_as<T, EventBody>)
    return !value.valueless_by_exception() &&
           std::visit([](const auto& v) { return enums_valid(v); }, value);
  else
    return true;
}
template <typename T>
std::expected<std::string, Error> encode(const T& value, std::size_t cap) {
  std::string out;
  if (!write(out, value) || out.size() > cap) return invalid;
  return out;
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, std::size_t cap,
                               bool objects) {
  auto doc = Document::parse(bytes, cap);
  if (!doc) return invalid;
  return read<T>(*doc, 0, objects);
}
[[nodiscard]] std::expected<RunEvent, Error> decode_event(std::string_view);
}  // namespace akavion::protocol::telemetry::detail
