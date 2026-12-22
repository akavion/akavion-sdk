// Private closed response codec. Primitive/UTF-8 guards match historical_json;
// Protocol integers and discarded Content finiteness use lexical arithmetic;
// no floating point or generic recursive DOM is materialized.
#pragma once
#include "assessment_response_metadata.h"
namespace akavion::protocol::assessment_response_detail {
namespace base = historical_detail::base;
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
template <class T>
constexpr bool record = requires { Record<T>::fields; };
template <class T>
constexpr bool tagged_union = requires { typename T::Value; };
template <class T>
constexpr auto enum_values() {
  if constexpr (requires { Enum<T>::values; })
    return Enum<T>::values;
  else
    return historical_detail::enum_values<T>();
}
// The discarded Content number domain is the same pinned serde_json domain
// as M2h2 read_number in execution_profile_link_local.cc at 49a4b0bb. Reuse its
// lexical finite-bound comparison here without changing that reviewed module,
// materializing a double, or imposing Glaze's underflow refusal on serde.
struct NumberToken {
  std::string_view bytes;
  std::size_t cursor{};
  bool take(char c) {
    if (cursor < bytes.size() && bytes[cursor] == c) {
      ++cursor;
      return true;
    }
    return false;
  }
};
inline bool digit(char c) { return c >= '0' && c <= '9'; }
// Only acceptance is observed. Under pinned serde lexical nearest/ties-even,
// finite iff exact magnitude < 2^1024 - 2^970. This is a trusted-library
// premise, not a formal equivalence proof; see the M2g5 design record.
inline bool finite_number(NumberToken& doc) {
  (void)doc.take('-');
  const auto integer_begin = doc.cursor;
  if (doc.take('0')) {
    if (doc.cursor < doc.bytes.size() && digit(doc.bytes[doc.cursor]))
      return false;
  } else {
    if (doc.cursor == doc.bytes.size() || doc.bytes[doc.cursor] < '1' ||
        doc.bytes[doc.cursor] > '9')
      return false;
    while (doc.cursor < doc.bytes.size() && digit(doc.bytes[doc.cursor]))
      ++doc.cursor;
  }
  const auto integer_end = doc.cursor;
  auto fraction_begin = doc.cursor;
  auto fraction_end = doc.cursor;
  if (doc.take('.')) {
    fraction_begin = doc.cursor;
    while (doc.cursor < doc.bytes.size() && digit(doc.bytes[doc.cursor]))
      ++doc.cursor;
    fraction_end = doc.cursor;
    if (fraction_begin == fraction_end) return false;
  }
  bool negative_exp = false;
  bool exponent_overflow = false;
  std::uint32_t exponent = 0;
  if (doc.take('e') || doc.take('E')) {
    if (doc.take('-'))
      negative_exp = true;
    else
      (void)doc.take('+');
    const auto exponent_begin = doc.cursor;
    constexpr std::uint32_t max_exp = 2147483647;
    while (doc.cursor < doc.bytes.size() && digit(doc.bytes[doc.cursor])) {
      const auto next =
          static_cast<std::uint32_t>(doc.bytes[doc.cursor++] - '0');
      if (!exponent_overflow) {
        if (exponent > (max_exp - next) / 10)
          exponent_overflow = true;
        else
          exponent = exponent * 10 + next;
      }
    }
    if (doc.cursor == exponent_begin) return false;
  }
  bool zero = true;
  for (auto i = integer_begin; i < integer_end; ++i)
    if (doc.bytes[i] != '0') zero = false;
  auto first_fraction_nonzero = fraction_begin;
  while (first_fraction_nonzero < fraction_end &&
         doc.bytes[first_fraction_nonzero] == '0')
    ++first_fraction_nonzero;
  zero = zero && first_fraction_nonzero == fraction_end;

  // R de.rs: parse_exponent_overflow: a nonzero positive exponent overflow
  // rejects even when a very long leading-zero fraction could compensate it.
  if (exponent_overflow) return zero || negative_exp;
  if (zero) return true;

  // Compare the scientific decimal order to 308 using only subtractive
  // size_t arithmetic. Never narrow a mantissa length or convert a huge
  // exponent.
  const auto exp = static_cast<std::size_t>(exponent);
  std::size_t first_nonzero{};
  std::size_t order{};
  if (doc.bytes[integer_begin] != '0') {
    first_nonzero = integer_begin;
    order = integer_end - integer_begin - 1;
    if (negative_exp) {
      if (exp > order) return true;  // Negative order, including underflow.
      order -= exp;
    } else {
      if (order > 308 || exp > 308 - order) return false;
      order += exp;  // Proven <=308.
    }
  } else {
    first_nonzero = first_fraction_nonzero;
    // Nonzero fractional digit exists: distance+1 <= fraction_end <= size.
    const auto distance = first_fraction_nonzero - fraction_begin + 1;
    if (negative_exp || exp < distance) return true;
    order = exp - distance;
  }
  if (order < 308) return true;
  if (order > 308) return false;

  constexpr std::string_view midpoint =
      "179769313486231580793728971405303415079934132710037826936173778980"
      "444968292764750946649017977587207096330286416692887910946555547851"
      "940402630657488671505820681908902000708383676273854845817711531764"
      "475730270069855571366959622842914819860834936475292719074168444365"
      "510704342711559699508093042880177904174497792";
  static_assert(midpoint.size() == 309);
  const auto mantissa_end = fraction_end;
  auto cursor = first_nonzero;
  for (const auto expected : midpoint) {
    if (cursor < mantissa_end && doc.bytes[cursor] == '.') ++cursor;
    const auto actual = cursor < mantissa_end ? doc.bytes[cursor++] : '0';
    if (actual < expected) return true;
    if (actual > expected) return false;
  }
  // At order308 the remaining tail is fractional. It cannot bridge a unit gap
  // for a lower prefix; an equal prefix is already the rejected midpoint.
  // The entire mantissa was lexically consumed above: this is no input cap.
  return false;
}

// Internally tagged serde first materializes Content even for discarded unit
// payloads. Validate its strings and finite numeric domain without a DOM.
inline bool content(std::string_view bytes) {
  bytes = base::trim(bytes);
  if (bytes.empty()) return false;
  if (bytes.front() == '{') {
    std::vector<std::pair<std::string, glz::raw_json>> fields;
    if (glz::read<base::strict>(fields, bytes)) return false;
    for (const auto& [k, v] : fields)
      if (!historical_detail::utf8(k) || !content(v.str)) return false;
    return true;
  }
  if (bytes.front() == '[') {
    std::vector<glz::raw_json> values;
    if (glz::read<base::strict>(values, bytes)) return false;
    for (const auto& v : values)
      if (!content(v.str)) return false;
    return true;
  }
  if (bytes.front() == '"') {
    std::string v;
    return !glz::read<base::strict>(v, bytes) && historical_detail::utf8(v);
  }
  if (bytes == "null" || bytes == "true" || bytes == "false") return true;
  NumberToken token{bytes};
  return finite_number(token) && token.cursor == bytes.size();
}
template <class T>
bool read_value(T& value, std::string_view bytes);
template <class T>
bool write_value(std::string& out, const T& value);
template <class T>
bool read_record(T& value, std::string_view bytes, bool tagged = false) {
  if (bytes.empty() || bytes.front() != '{') return false;
  constexpr auto metadata = Record<T>::fields;
  constexpr auto count = std::tuple_size_v<decltype(metadata)>;
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, count + 1> fields;
  if (glz::read<base::strict>(fields, bytes)) return false;
  std::array<bool, count> seen{};
  bool tag_seen = false;
  for (const auto& [key, raw] : fields) {
    if (tagged && key == "kind") {
      if (tag_seen) return false;
      tag_seen = true;
      continue;
    }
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
  return (!tagged || tag_seen) &&
         std::ranges::all_of(seen, [](bool b) { return b; });
}
template <class T>
bool read_value(T& value, std::string_view bytes) {
  bytes = base::trim(bytes);
  if constexpr (tagged_union<T>) {
    // Tag discovery preserves duplicate keys; variant records reject unknown
    // keys.
    std::vector<std::pair<std::string, glz::raw_json>> fields;
    if (bytes.empty() || bytes.front() != '{' ||
        glz::read<base::strict>(fields, bytes))
      return false;
    std::string tag;
    bool seen = false;
    for (const auto& [k, r] : fields)
      if (k == "kind") {
        if (seen || glz::read<base::strict>(tag, r.str)) return false;
        seen = true;
      }
    if (!seen || !content(bytes)) return false;
    bool okay = false;
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (
          [&] {
            using V = std::variant_alternative_t<I, typename T::Value>;
            if (tag == Tagged<V>::kind) {
              V v{};
              if (std::tuple_size_v<decltype(Record<V>::fields)> == 0 ||
                  read_record(v, bytes, true)) {
                value.value = std::move(v);
                okay = true;
              }
            }
          }(),
          ...);
    }(std::make_index_sequence<std::variant_size_v<typename T::Value>>{});
    return okay;
  } else if constexpr (record<T>)
    return read_record(value, bytes);
  else if constexpr (std::same_as<T, assessment::Decimal>) {
    std::string s;
    if (glz::read<base::strict>(s, bytes) || s.empty() || s.size() > 20 ||
        (s.size() > 1 && s[0] == '0') ||
        !std::ranges::all_of(s, [](char c) { return c >= '0' && c <= '9'; }))
      return false;
    std::uint64_t n{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return false;
    value = assessment::Decimal(n);
    return true;
  } else if constexpr (base::Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes)) return false;
    value = std::move(inner);
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string s;
    if (glz::read<base::strict>(s, bytes)) return false;
    for (auto candidate : enum_values<T>())
      if (s == label(candidate)) {
        value = candidate;
        return true;
      }
    return false;
  } else if constexpr (std::same_as<T, std::int64_t>) {
    // decode() first validates the whole JSON with strict glz::skip. That pass
    // rejects leading-zero and plus-prefixed tokens before this range reader.
    if (bytes.empty() || bytes == "-0") return false;
    auto digits = bytes;
    if (digits.front() == '-') digits.remove_prefix(1);
    if (digits.empty() || !std::ranges::all_of(digits, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto r =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return r.ec == std::errc{} && r.ptr == bytes.data() + bytes.size();
  } else
    return historical_detail::read_value(value, bytes);
}
template <class T>
bool write_record(std::string& out, const T& value, bool tagged = false) {
  out += '{';
  bool first = true, okay = true;
  if constexpr (requires { Tagged<T>::kind; })
    if (tagged) {
      out += "\"kind\":";
      okay = base::write_string(out, Tagged<T>::kind);
      first = false;
    }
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
      Record<T>::fields);
  out += '}';
  return okay;
}
template <class T>
bool write_value(std::string& out, const T& value) {
  if constexpr (tagged_union<T>) {
    if (value.value.valueless_by_exception()) return false;
    return std::visit([&](const auto& v) { return write_record(out, v, true); },
                      value.value);
  } else if constexpr (record<T>)
    return write_record(out, value);
  else if constexpr (std::same_as<T, assessment::Decimal>)
    return base::write_string(out, std::to_string(value.value()));
  else if constexpr (base::Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto s = label(value);
    return !s.empty() && base::write_string(out, s);
  } else if constexpr (std::same_as<T, std::int64_t>) {
    std::array<char, 20> digits{};
    auto r = std::to_chars(digits.data(), digits.data() + digits.size(), value);
    if (r.ec != std::errc{}) return false;
    out.append(digits.data(), static_cast<std::size_t>(r.ptr - digits.data()));
    return true;
  } else
    return historical_detail::write_value(out, value);
}
template <class T>
std::expected<T, Error> decode(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > assessment::max_response_bytes ||
      !historical_detail::bounded_depth(bytes) ||
      !historical_detail::utf8(bytes))
    return invalid;
  glz::skip s{};
  if (glz::read<base::strict>(s, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes)) return invalid;
  return value;
}
template <class T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return invalid;
  return out;
}
}  // namespace akavion::protocol::assessment_response_detail
