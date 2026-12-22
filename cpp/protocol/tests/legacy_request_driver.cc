// Development-only bounded M2b driver; production readers remain Rust.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "akavion/protocol/legacy_request.h"
namespace {
using akavion::protocol::Error;
using akavion::protocol::error_label;
using namespace akavion::protocol::legacy;
std::optional<std::string> decode_hex(std::string_view text) {
  if (text.size() % 2 != 0) return std::nullopt;
  std::string bytes;
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto digit = [](char byte) -> int {
      if (byte >= '0' && byte <= '9') return byte - '0';
      if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
      return -1;
    };
    const int high = digit(text[index]);
    const int low = digit(text[index + 1]);
    if (high < 0 || low < 0) return std::nullopt;
    bytes += static_cast<char>(high * 16 + low);
  }
  return bytes;
}

std::string encode_hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (char byte : bytes) {
    const auto value = static_cast<unsigned char>(byte);
    result += digits[value >> 4];
    result += digits[value & 15];
  }
  return result;
}

bool number(std::istringstream& tokens, std::uint64_t& value) {
  std::string token;
  if (!(tokens >> token)) return false;
  const auto result =
      std::from_chars(token.data(), token.data() + token.size(), value);
  return result.ec == std::errc{} && result.ptr == token.data() + token.size();
}

std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto payload = decode_hex(frame.substr(tab + 1));
  if (!payload) return "invalid_artifact";
  const auto op = frame.substr(0, tab);
  std::istringstream tokens(*payload);
  std::uint64_t now{}, later{};
  if (!number(tokens, now) || !number(tokens, later)) return "invalid_artifact";
  std::expected<Request, Error> request =
      std::unexpected(Error::InvalidArtifact);
  std::optional<std::string> written;
  if (op == "request_parse") {
    const auto newline = payload->find('\n');
    if (newline == std::string::npos) return "invalid_artifact";
    std::string extra_header;
    std::istringstream header(payload->substr(0, newline));
    std::uint64_t header_now{}, header_later{};
    if (!number(header, header_now) || !number(header, header_later) ||
        (header >> extra_header))
      return "invalid_artifact";
    const auto bytes = std::string_view(*payload).substr(newline + 1);
    // Preserve a sanitizer redzone at the exact external-input boundary.
    const auto storage = std::make_unique_for_overwrite<char[]>(bytes.size());
    std::ranges::copy(bytes, storage.get());
    request = Request::parse({storage.get(), bytes.size()}, now);
  } else if (op == "request_new") {
    RequestInputs value;
    std::string id, framework;
    std::uint64_t dense{}, single{}, vllm{}, count{}, memory{}, n{};
    if (!(tokens >> id) || !number(tokens, value.created_at) ||
        !(tokens >> framework) || !number(tokens, dense) ||
        !number(tokens, single) || !number(tokens, vllm) ||
        !number(tokens, count) || !number(tokens, memory) ||
        !number(tokens, n) || dense > 1 || single > 1 || vllm > 1 ||
        count > 255 || memory > 65535 || n > 8)
      return "invalid_artifact";
    const auto decoded =
        id == "-" ? std::optional<std::string>{""} : decode_hex(id);
    if (!decoded) return "invalid_artifact";
    value.request_id = *decoded;
    if (framework == "trl_grpo")
      value.capabilities.framework = Framework::TrlGrpo;
    else if (framework == "verl_ppo")
      value.capabilities.framework = Framework::VerlPpo;
    else
      return "invalid_artifact";
    value.capabilities.dense_model = dense != 0;
    value.capabilities.single_process = single != 0;
    value.capabilities.vllm = vllm != 0;
    value.capabilities.gpu_count = static_cast<std::uint8_t>(count);
    value.capabilities.memory_gib_per_gpu = static_cast<std::uint16_t>(memory);
    for (std::uint64_t index = 0; index < n; ++index) {
      std::string name;
      if (!(tokens >> name)) return "invalid_artifact";
      bool found = false;
      for (const auto bundle : {Bundle::Baseline, Bundle::RescoreFusion,
                                Bundle::RowPacking, Bundle::Composed}) {
        if (label(bundle) == name) {
          value.permitted_bundles.push_back(bundle);
          found = true;
          break;
        }
      }
      if (!found) return "invalid_artifact";
    }
    const auto bytes = serialize_value(value);
    if (!bytes) return "invalid_artifact";
    written = *bytes;
    request = Request::create(std::move(value), now);
  } else
    return "invalid_artifact";
  std::string extra;
  if (op != "request_parse" && (tokens >> extra)) return "invalid_artifact";
  if (!request)
    return std::string(error_label(request.error())) +
           (written ? "\t" + encode_hex(*written) : "");
  const auto bytes = request->value_bytes();
  if (!bytes) return "invalid_artifact";
  const auto& fields = request->fields();
  const auto& caps = fields.capabilities;
  std::ostringstream facts;
  facts << label(fields.schema) << ' ' << encode_hex(fields.request_id) << ' '
        << fields.created_at << ' ' << label(fields.profile) << ' '
        << label(caps.framework) << ' ' << std::boolalpha << caps.dense_model
        << ' ' << caps.single_process << ' ' << caps.vllm << ' '
        << static_cast<unsigned>(caps.gpu_count) << ' '
        << caps.memory_gib_per_gpu;
  for (const auto bundle : fields.permitted_bundles)
    facts << ' ' << label(bundle);
  const auto recheck = request->validate(later);
  return "ok\t" + encode_hex(*bytes) + "\t" + facts.str() + "\t" +
         (request->original_bytes() ? encode_hex(*request->original_bytes())
                                    : "-") +
         "\t" + (recheck ? "ok" : std::string(error_label(recheck.error())));
}
}  // namespace
int main() {
  try {
    std::string frame;
    char byte = 0;
    while (std::cin.get(byte)) {
      if (byte == '\n') {
        std::cout << reply(frame) << '\n';
        frame.clear();
      } else {
        frame += byte;
        if (frame.size() >= 32768) {
          std::cout << "invalid_artifact\n";
          return 0;
        }
      }
    }
    if (!frame.empty()) std::cout << "invalid_artifact\n";
    return std::cout ? 0 : 1;
  } catch (...) {
    std::cerr << "m2b_driver_failure\n";
    return 1;
  }
}
