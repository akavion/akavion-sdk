#include "execution_profile_link_local.h"

#include <cstddef>
#include <cstdint>
#include <glaze/glaze.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace akavion::protocol::execution::profile_link_detail {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
constexpr std::string_view raw_key = "$serde_json::private::RawValue";
struct StringOptions : glz::opts {
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
};
constexpr auto string_options = [] {
  StringOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.partial_read = false;
  options.minified = false;
  options.internal = 0;
  return options;
}();
bool whitespace(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}
bool digit(char c) { return c >= '0' && c <= '9'; }

// A(value): string payload, projected object bindings, or unobserved value.
// No recursive ownership. Never perform ordinary map insertion/merge.
using Value = std::variant<std::monostate, std::string, LocalBindings>;
std::optional<std::string> string_observation(Value value) {
  if (auto* text = std::get_if<std::string>(&value)) return std::move(*text);
  return std::nullopt;
}
enum class Phase : std::uint8_t {
  RootValue,
  RootEnd,
  ArrayFirst,
  ArrayValue,
  ArrayAfter,
  ObjectFirst,
  ObjectKey,
  ObjectValue,
  ObjectAfter,
  RawAwait,
  RawEnd
};
enum class Key : std::uint8_t {
  Other,
  Candidate,
  Profile,
  Schema,
  Runtime,
  Status,
  Factory,
  Artifact,
  Build,
  Abi,
  Native,
  Record
};
struct Frame {
  Phase phase{Phase::RootValue};
  Key key{Key::Other};
  LocalBindings bindings;
  Value value;
};
struct Document {
  explicit Document(std::string input) : bytes(std::move(input)), frames(1) {}
  std::string bytes;
  std::size_t cursor{};
  std::vector<Frame> frames;
  void space() {
    while (cursor < bytes.size() && whitespace(bytes[cursor])) ++cursor;
  }
  bool take(char c) {
    if (cursor == bytes.size() || bytes[cursor] != c) return false;
    ++cursor;
    return true;
  }
};

// Find one complete quoted token, then use ONLY Glaze's string leaf reader.
// No Glaze whole-document, skip, generic, number, map or depth prepass occurs.
// The scanner does not claim to validate escapes; the leaf reader does that.
std::expected<std::string, Error> read_string(Document& doc) {
  const auto start = doc.cursor;
  if (!doc.take('"')) return invalid;
  while (doc.cursor < doc.bytes.size()) {
    const auto c = doc.bytes[doc.cursor++];
    if (c == '\\') {
      if (doc.cursor == doc.bytes.size()) return invalid;
      ++doc.cursor;
    } else if (c == '"') {
      const std::string_view token(doc.bytes.data() + start,
                                   doc.cursor - start);
      std::string result;
      if (glz::read<string_options>(result, token)) return invalid;
      return result;
    }
  }
  return invalid;
}

// Only acceptance is observed. Under pinned serde lexical nearest/ties-even,
// finite iff exact magnitude < 2^1024 - 2^970. This is a trusted-library
// premise, not a formal equivalence proof; see the M2g5 design record.
bool read_number(Document& doc) {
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

bool literal(Document& doc, std::string_view text) {
  if (text.size() > doc.bytes.size() - doc.cursor ||
      std::string_view(doc.bytes).substr(doc.cursor, text.size()) != text)
    return false;
  doc.cursor += text.size();
  return true;
}
bool deliver(Document& doc, Value value) {
  if (doc.frames.empty()) return false;
  auto& frame = doc.frames.back();
  switch (frame.phase) {
    case Phase::RootValue:
      frame.value = std::move(value);
      frame.phase = Phase::RootEnd;
      return true;
    case Phase::ArrayValue:
      frame.phase = Phase::ArrayAfter;
      return true;
    case Phase::ObjectValue:
      switch (frame.key) {
        case Key::Candidate:
          frame.bindings.candidate_sha256 =
              string_observation(std::move(value));
          break;
        case Key::Profile:
          frame.bindings.profile_id = string_observation(std::move(value));
          break;
        case Key::Schema:
          frame.bindings.schema = string_observation(std::move(value));
          break;
        case Key::Runtime:
          frame.bindings.runtime_version = string_observation(std::move(value));
          break;
        case Key::Status:
          frame.bindings.status = string_observation(std::move(value));
          break;
        case Key::Factory:
          frame.bindings.factory_sha256 = string_observation(std::move(value));
          break;
        case Key::Artifact:
          frame.bindings.artifact_sha256 = string_observation(std::move(value));
          break;
        case Key::Build:
          frame.bindings.build_identity = string_observation(std::move(value));
          break;
        case Key::Abi:
          frame.bindings.abi = string_observation(std::move(value));
          break;
        case Key::Native: {
          frame.bindings.native.reset();
          if (auto* obj = std::get_if<LocalBindings>(&value);
              obj && obj->native_keys_only && obj->native_keys == 7 &&
              obj->artifact_sha256 && obj->build_identity && obj->abi)
            frame.bindings.native = NativeBinding{
                std::move(*obj->artifact_sha256),
                std::move(*obj->build_identity), std::move(*obj->abi)};
          break;
        }
        case Key::Record: {
          frame.bindings.record.reset();
          if (auto* obj = std::get_if<LocalBindings>(&value))
            frame.bindings.record = RecordObservation{
                std::move(obj->factory_sha256), std::move(obj->native)};
          break;
        }
        case Key::Other:
          break;
      }
      frame.phase = Phase::ObjectAfter;
      return true;
    case Phase::RawAwait:
      frame.value = std::move(value);
      frame.phase = Phase::RawEnd;
      return true;
    default:
      return false;
  }
}
bool close_container(Document& doc, Value value) {
  if (doc.frames.size() <= 1) return false;
  doc.frames.pop_back();
  return deliver(doc, std::move(value));
}
bool begin_value(Document& doc) {
  doc.space();
  if (doc.cursor == doc.bytes.size()) return false;
  const auto c = doc.bytes[doc.cursor];
  if (c == '{' || c == '[') {
    // One root sentinel plus <=127 simultaneous JSON containers per document.
    // R decrements its initial 128 and refuses when remaining_depth becomes 0.
    if (doc.frames.size() >= 128) return false;
    ++doc.cursor;
    Frame frame;
    frame.phase = c == '{' ? Phase::ObjectFirst : Phase::ArrayFirst;
    doc.frames.push_back(std::move(frame));
    return true;
  }
  if (c == '"') {
    auto text = read_string(doc);
    return text && deliver(doc, std::move(*text));
  }
  const auto valid = c == 'n'   ? literal(doc, "null")
                     : c == 't' ? literal(doc, "true")
                     : c == 'f' ? literal(doc, "false")
                                : read_number(doc);
  return valid && deliver(doc, std::monostate{});
}
}  // namespace

std::expected<LocalBindings, Error> parse_local(std::string_view bytes) {
  // Every document owns its bytes. Stable pointees avoid string_view
  // invalidation on vector growth/SSO moves; no recursive parse/destructor or
  // global raw cap.
  std::vector<std::unique_ptr<Document>> documents;
  documents.push_back(std::make_unique<Document>(std::string(bytes)));
  for (;;) {
    auto& doc = *documents.back();
    doc.space();
    switch (doc.frames.back().phase) {
      case Phase::RootEnd: {
        if (doc.cursor != doc.bytes.size()) return invalid;
        auto result = std::move(doc.frames.back().value);
        documents.pop_back();
        if (documents.empty()) {
          if (auto* object = std::get_if<LocalBindings>(&result))
            return std::move(*object);
          return LocalBindings{};  // Scalar/array roots index as null at both
                                   // keys.
        }
        if (!deliver(*documents.back(), std::move(result))) return invalid;
        break;
      }
      case Phase::RootValue:
      case Phase::ArrayValue:
      case Phase::ObjectValue:
        if (!begin_value(doc)) return invalid;
        break;
      case Phase::ArrayFirst:
        if (doc.take(']')) {
          if (!close_container(doc, std::monostate{})) return invalid;
        } else
          doc.frames.back().phase = Phase::ArrayValue;
        break;
      case Phase::ArrayAfter:
        if (doc.take(']')) {
          if (!close_container(doc, std::monostate{})) return invalid;
        } else if (doc.take(','))
          doc.frames.back().phase = Phase::ArrayValue;
        else
          return invalid;
        break;
      case Phase::ObjectFirst:
        if (doc.take('}')) {
          if (!close_container(doc, LocalBindings{})) return invalid;
          break;
        }
        [[fallthrough]];
      case Phase::ObjectKey: {
        const bool first = doc.frames.back().phase == Phase::ObjectFirst;
        auto key = read_string(doc);
        if (!key) return invalid;
        doc.space();
        if (!doc.take(':')) return invalid;
        doc.space();
        if (first && *key == raw_key) {
          // BoxedFromString uses deserialize_str, NOT a recursively unwrapped
          // Value that merely happens to become a string. Require a literal.
          auto embedded = read_string(doc);
          if (!embedded) return invalid;
          doc.frames.back().phase = Phase::RawAwait;
          documents.push_back(std::make_unique<Document>(std::move(*embedded)));
          // No reference into either stack is used after its growth.
        } else {
          auto& frame = doc.frames.back();
          frame.key = *key == "candidate_sha256"  ? Key::Candidate
                      : *key == "profile_id"      ? Key::Profile
                      : *key == "schema"          ? Key::Schema
                      : *key == "runtime_version" ? Key::Runtime
                      : *key == "status"          ? Key::Status
                      : *key == "factory_sha256"  ? Key::Factory
                      : *key == "artifact_sha256" ? Key::Artifact
                      : *key == "build_identity"  ? Key::Build
                      : *key == "abi"             ? Key::Abi
                      : *key == "native"          ? Key::Native
                      : *key == "record"          ? Key::Record
                                                  : Key::Other;
          if (frame.key == Key::Artifact)
            frame.bindings.native_keys |= 1;
          else if (frame.key == Key::Build)
            frame.bindings.native_keys |= 2;
          else if (frame.key == Key::Abi)
            frame.bindings.native_keys |= 4;
          else
            frame.bindings.native_keys_only = false;
          doc.frames.back().phase = Phase::ObjectValue;
        }
        break;
      }
      case Phase::ObjectAfter:
        if (doc.take('}')) {
          auto bindings = std::move(doc.frames.back().bindings);
          if (!close_container(doc, std::move(bindings))) return invalid;
        } else if (doc.take(','))
          doc.frames.back().phase = Phase::ObjectKey;
        else
          return invalid;
        break;
      case Phase::RawEnd: {
        // Extra outer members (including a comma/trailing comma) fail end_map.
        if (!doc.take('}')) return invalid;
        auto value = std::move(doc.frames.back().value);
        if (!close_container(doc, std::move(value))) return invalid;
        break;
      }
      case Phase::RawAwait:
        return invalid;  // Suspended documents cannot be current until
                         // delivered.
    }
  }
}
}  // namespace akavion::protocol::execution::profile_link_detail
