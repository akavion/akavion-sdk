#include "telemetry_json.h"

#include <cmath>
namespace akavion::protocol::telemetry::detail {
namespace {
struct StringOptions : glz::opts {
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
};
constexpr auto string_options = [] {
  StringOptions o{};
  o.null_terminated = false;
  o.comments = false;
  o.partial_read = false;
  o.internal = 0;
  return o;
}();
bool digit(char c) { return c >= '0' && c <= '9'; }
struct Parser {
  Document doc;
  std::size_t cursor{};
  void space() {
    while (cursor < doc.bytes.size() &&
           (doc.bytes[cursor] == ' ' || doc.bytes[cursor] == '\n' ||
            doc.bytes[cursor] == '\r' || doc.bytes[cursor] == '\t'))
      ++cursor;
  }
  bool take(char c) {
    if (cursor == doc.bytes.size() || doc.bytes[cursor] != c) return false;
    ++cursor;
    return true;
  }
  std::expected<std::string, Error> string() {
    const auto begin = cursor;
    if (!take('"')) return invalid;
    while (cursor < doc.bytes.size()) {
      char c = doc.bytes[cursor++];
      if (static_cast<unsigned char>(c) < 0x20U) return invalid;
      if (c == '\\') {
        if (cursor == doc.bytes.size()) return invalid;
        ++cursor;
      } else if (c == '"') {
        std::string out;
        if (glz::read<string_options>(out,
                                      doc.bytes.substr(begin, cursor - begin)))
          return invalid;
        return out;
      }
    }
    return invalid;
  }
  bool number() {
    (void)take('-');
    if (take('0')) {
      if (cursor < doc.bytes.size() && digit(doc.bytes[cursor])) return false;
    } else {
      if (cursor == doc.bytes.size() || doc.bytes[cursor] < '1' ||
          doc.bytes[cursor] > '9')
        return false;
      while (cursor < doc.bytes.size() && digit(doc.bytes[cursor])) ++cursor;
    }
    if (take('.')) {
      const auto begin = cursor;
      while (cursor < doc.bytes.size() && digit(doc.bytes[cursor])) ++cursor;
      if (begin == cursor) return false;
    }
    if (take('e') || take('E')) {
      if (!take('-')) (void)take('+');
      const auto begin = cursor;
      while (cursor < doc.bytes.size() && digit(doc.bytes[cursor])) ++cursor;
      if (begin == cursor) return false;
    }
    return true;
  }
  std::expected<std::size_t, Error> node(std::size_t depth) {
    space();
    if (cursor == doc.bytes.size()) return invalid;
    const auto index = doc.nodes.size();
    const auto begin = cursor;
    const auto first = doc.bytes[cursor];
    Shape shape = Shape::Null;
    if (first == '{' || first == '[') {
      if (depth >= 127) return invalid;
      shape = first == '{' ? Shape::Object : Shape::Array;
      doc.nodes.push_back(Node{shape, begin, 0, {}, {}, {}});
      ++cursor;
      space();
      const char close = first == '{' ? '}' : ']';
      if (!take(close))
        while (true) {
          std::string key;
          if (shape == Shape::Object) {
            auto k = string();
            if (!k) return invalid;
            key = std::move(*k);
            space();
            if (!take(':')) return invalid;
          }
          auto child = node(depth + 1);
          if (!child) return invalid;
          doc.nodes[index].children.push_back(*child);
          if (shape == Shape::Object)
            doc.nodes[index].keys.push_back(std::move(key));
          space();
          if (take(close)) break;
          if (!take(',')) return invalid;
          space();
        }
    } else {
      std::string text;
      if (first == '"') {
        shape = Shape::String;
        auto s = string();
        if (!s) return invalid;
        text = std::move(*s);
      } else if (first == '-' || digit(first)) {
        shape = Shape::Number;
        if (!number()) return invalid;
      } else {
        std::string_view token;
        if (first == 't') {
          shape = Shape::Boolean;
          token = "true";
        } else if (first == 'f') {
          shape = Shape::Boolean;
          token = "false";
        } else if (first == 'n')
          token = "null";
        else
          return invalid;
        if (doc.bytes.substr(cursor, token.size()) != token) return invalid;
        cursor += token.size();
      }
      doc.nodes.push_back(Node{shape, begin, 0, std::move(text), {}, {}});
    }
    doc.nodes[index].end = cursor;
    return index;
  }
};
}  // namespace
bool utf8(std::string_view s) {
  for (std::size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i++]);
    if (c < 0x80) continue;
    std::size_t more{};
    std::uint32_t cp{};
    std::uint32_t min{};
    if (c >= 0xc2 && c <= 0xdf) {
      more = 1;
      cp = c & 0x1fU;
      min = 0x80;
    } else if (c >= 0xe0 && c <= 0xef) {
      more = 2;
      cp = c & 0xfU;
      min = 0x800;
    } else if (c >= 0xf0 && c <= 0xf4) {
      more = 3;
      cp = c & 7U;
      min = 0x10000;
    } else
      return false;
    if (more > s.size() - i) return false;
    for (std::size_t j = 0; j < more; ++j) {
      auto b = static_cast<unsigned char>(s[i++]);
      if ((b & 0xc0U) != 0x80U) return false;
      cp = (cp << 6U) | (b & 0x3fU);
    }
    if (cp < min || cp > 0x10ffffU || (cp >= 0xd800U && cp <= 0xdfffU))
      return false;
  }
  return true;
}
std::expected<Document, Error> Document::parse(std::string_view bytes,
                                               std::size_t cap) {
  if (bytes.empty() || bytes.size() > cap || !utf8(bytes)) return invalid;
  Parser parser{Document{bytes, {}}};
  auto root = parser.node(0);
  if (!root) return invalid;
  parser.space();
  if (parser.cursor != bytes.size()) return invalid;
  return std::move(parser.doc);
}
bool quote(std::string& out, std::string_view text) {
  if (!utf8(text)) return false;
  constexpr std::string_view hex = "0123456789abcdef";
  out += '"';
  for (char raw : text) {
    const auto c = static_cast<unsigned char>(raw);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out += hex[c >> 4U];
          out += hex[c & 15U];
        } else
          out += static_cast<char>(c);
    }
  }
  out += '"';
  return true;
}
std::expected<RunEvent, Error> decode_event(std::string_view bytes) {
  auto doc = Document::parse(bytes, max_record_bytes);
  if (!doc) return invalid;
  const auto& root = doc->nodes[0];
  constexpr std::array names{
      "schema", "run_id",  "emitter_id",      "seq", "kind",
      "utc_ns", "mono_ns", "consent_version", "body"};
  if (root.shape != Shape::Object || root.children.size() != names.size())
    return invalid;
  std::array<std::size_t, names.size()> positions{};
  std::array<bool, names.size()> seen{};
  for (std::size_t i = 0; i < root.children.size(); ++i) {
    auto it = std::ranges::find(names, root.keys[i]);
    if (it == names.end()) return invalid;
    auto p = static_cast<std::size_t>(it - names.begin());
    if (seen[p]) return invalid;
    seen[p] = true;
    positions[p] = root.children[i];
  }
  if (!std::ranges::all_of(seen, [](bool present) { return present; }))
    return invalid;
  auto schema = read<EventSchema>(*doc, positions[0], true);
  auto run = read<UuidV4>(*doc, positions[1], true);
  auto emitter = read<UuidV4>(*doc, positions[2], true);
  auto seq = read<std::uint64_t>(*doc, positions[3], true);
  auto k = read<Kind>(*doc, positions[4], true);
  auto utc = read<std::uint64_t>(*doc, positions[5], true);
  auto mono = read<std::uint64_t>(*doc, positions[6], true);
  auto consent = read<ConsentVersion>(*doc, positions[7], true);
  if (!schema || !run || !emitter || !seq || !k || !utc || !mono || !consent)
    return invalid;
  // Parse the actual raw payload under its own cap and strict typed object
  // shape; no untagged body guessing and no generic map acceptance.
  const auto raw = doc->raw(positions[8]);
  std::expected<EventBody, Error> body = invalid;
  auto decode_body = [&]<typename T>() -> std::expected<EventBody, Error> {
    auto value = decode<T>(raw, max_record_bytes, true);
    if (!value) return invalid;
    return EventBody{std::move(*value)};
  };
  switch (*k) {
    case Kind::RunStarted:
      body = decode_body.operator()<RunStarted>();
      break;
    case Kind::EmitterStarted:
      body = decode_body.operator()<EmitterStarted>();
      break;
    case Kind::Heartbeat:
      body = decode_body.operator()<Heartbeat>();
      break;
    case Kind::Progress:
      body = decode_body.operator()<Progress>();
      break;
    case Kind::Metrics:
      body = decode_body.operator()<Metrics>();
      break;
    case Kind::Eval:
      body = decode_body.operator()<Eval>();
      break;
    case Kind::Failure:
      body = decode_body.operator()<Failure>();
      break;
    case Kind::GpuVisibility:
      body = decode_body.operator()<GpuVisibility>();
      break;
    case Kind::GpuBinding:
      body = decode_body.operator()<GpuBinding>();
      break;
    case Kind::ProcessInterval:
      body = decode_body.operator()<ProcessInterval>();
      break;
    case Kind::RunEnded:
      body = decode_body.operator()<RunEnded>();
      break;
    case Kind::OutboxDrops:
      body = decode_body.operator()<OutboxDrops>();
      break;
  }
  if (!body) return invalid;
  return RunEvent{*schema, *run,  *emitter, *seq,
                  *utc,    *mono, *consent, std::move(*body)};
}
}  // namespace akavion::protocol::telemetry::detail
