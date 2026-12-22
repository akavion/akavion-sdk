// Isolated fixed-shape codec. See docs/compatibility.md.
#pragma once
#include <utility>

#include "run_intent_metadata.h"
namespace akavion::protocol::m2h1::detail {
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
// Enforce the observed serde counted-container safety ceiling before Glaze's
// whole-document syntax/UTF8 pass. Strings/escaped quotes cannot add nesting.
// Typed successful records here are shallow; unknown/deep subtrees cannot pass.
inline bool bounded_depth(std::string_view bytes) {
  std::size_t depth = 0;
  bool quoted = false, escaped = false;
  for (const char c : bytes) {
    if (quoted) {
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"')
        quoted = false;
    } else if (c == '"')
      quoted = true;
    else if (c == '{' || c == '[') {
      if (++depth >= 128) return false;
    } else if (c == '}' || c == ']') {
      if (depth == 0) return false;
      --depth;
    }
  }
  return !quoted && depth == 0;
}
// Reject C++ strings that have no Rust String counterpart. No normalization.
inline bool utf8(std::string_view text) {
  for (std::size_t i = 0; i < text.size();) {
    const auto a = static_cast<unsigned char>(text[i++]);
    if (a < 0x80) continue;
    std::size_t count = 0;
    unsigned char low = 0x80, high = 0xbf;
    if (a >= 0xc2 && a <= 0xdf)
      count = 1;
    else if (a >= 0xe0 && a <= 0xef) {
      count = 2;
      if (a == 0xe0) low = 0xa0;
      if (a == 0xed) high = 0x9f;
    } else if (a >= 0xf0 && a <= 0xf4) {
      count = 3;
      if (a == 0xf0) low = 0x90;
      if (a == 0xf4) high = 0x8f;
    } else
      return false;
    if (text.size() - i < count) return false;
    const auto b = static_cast<unsigned char>(text[i]);
    if (b < low || b > high) return false;
    ++i;
    for (std::size_t n = 1; n < count; ++n) {
      const auto c = static_cast<unsigned char>(text[i++]);
      if (c < 0x80 || c > 0xbf) return false;
    }
  }
  return true;
}
template <typename T>
constexpr bool record = run::IntentDto<T> || std::same_as<T, run::Costs>;
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = base::trim(bytes);
  if constexpr (record<T>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    constexpr auto metadata = fields_for<T>();
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    // Nonmovable Glaze container stays local; keys are decoded so escaped
    // duplicate aliases cannot bypass seen[]. Raw JSON owns its bytes.
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<base::strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false, okay = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... f) {
            (
                [&] {
                  if (key == f.key) {
                    found = true;
                    if (seen[index])
                      okay = false;
                    else {
                      seen[index] = true;
                      okay = read_value(value.*(f.member), raw.str);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !okay) return false;
    }
    return std::ranges::all_of(seen, [](bool present) { return present; });
  } else if constexpr (base::Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes)) return false;
    value = std::move(inner);
    return true;
  } else if constexpr (std::same_as<T, std::vector<run::Pair>>) {
    if (bytes.empty() || bytes.front() != '[') return false;
    // Arbitrary element count within the caller's byte bound. V4's one-slot
    // attachment reader and validation's eight-pair bound do not apply here.
    std::vector<glz::raw_json> elements;
    if (glz::read<base::strict>(elements, bytes)) return false;
    value.clear();
    value.reserve(elements.size());
    for (const auto& raw : elements) {
      run::Pair pair{};
      if (!read_value(pair, raw.str)) return false;
      value.push_back(std::move(pair));
    }
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<base::strict>(text, bytes)) return false;
    for (const auto candidate : enum_values<T>()) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::same_as<T, std::uint64_t>) {
    // Complete JSON syntax was checked before this lexical unsigned parse.
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto result =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return result.ec == std::errc{} &&
           result.ptr == bytes.data() + bytes.size();
  } else {
    static_assert(std::same_as<T, bool> || std::same_as<T, std::string>);
    return !glz::read<base::strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, std::size_t cap) {
  if (bytes.empty() || bytes.size() > cap || !bounded_depth(bytes))
    return invalid;
  glz::skip skipped{};
  if (glz::read<base::strict>(skipped, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes)) return invalid;
  return value;
}
// read_value<Intent/Live> deliberately has no byte cap: future typed embedding
// must check its outer document, never call a standalone named parser here.
template <typename T>
bool representable(const T& value) {
  if constexpr (record<T>)
    return std::apply(
        [&](const auto&... f) {
          return (representable(value.*(f.member)) && ...);
        },
        fields_for<T>());
  else if constexpr (base::Optional<T>::value)
    return !value || representable(*value);
  else if constexpr (std::same_as<T, std::vector<run::Pair>>)
    return std::ranges::all_of(value,
                               [](const auto& p) { return representable(p); });
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else if constexpr (std::same_as<T, std::string>)
    return utf8(value);
  else
    return true;
}
template <typename T>
bool write_value(std::string& out, const T& value) {
  if constexpr (record<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... f) {
          (
              [&] {
                if (!first) out += ',';
                first = false;
                okay = okay && base::write_string(out, f.key);
                out += ':';
                okay = okay && write_value(out, value.*(f.member));
              }(),
              ...);
        },
        fields_for<T>());
    out += '}';
    return okay;
  } else if constexpr (base::Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (std::same_as<T, std::vector<run::Pair>>) {
    out += '[';
    bool first = true;
    for (const auto& p : value) {
      if (!first) out += ',';
      first = false;
      if (!write_value(out, p)) return false;
    }
    out += ']';
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && base::write_string(out, name);
  } else if constexpr (std::same_as<T, std::string>) {
    return utf8(value) && base::write_string(out, value);
  } else if constexpr (std::same_as<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else {
    static_assert(std::same_as<T, std::uint64_t>);
    std::array<char, 20> digits{};
    const auto result =
        std::to_chars(digits.data(), digits.data() + digits.size(), value);
    if (result.ec != std::errc{}) return false;
    out.append(digits.data(),
               static_cast<std::size_t>(result.ptr - digits.data()));
    return true;
  }
}
template <typename T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return invalid;
  return out;  // No output cap, validation or reparse.
}
}  // namespace akavion::protocol::m2h1::detail
