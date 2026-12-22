// Development-only bounded M2c2 driver. Never linked into customer artifacts.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "akavion/protocol/legacy_response.h"
namespace {
using namespace akavion::protocol;
using namespace akavion::protocol::legacy;
std::optional<std::string> decode_hex(std::string_view text) {
  if (text.size() % 2) return std::nullopt;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string result;
  for (std::size_t i = 0; i < text.size(); i += 2) {
    const int high = digit(text[i]), low = digit(text[i + 1]);
    if (high < 0 || low < 0) return std::nullopt;
    result += static_cast<char>(high * 16 + low);
  }
  return result;
}
std::string encode_hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (char c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    result += digits[b >> 4];
    result += digits[b & 15];
  }
  return result;
}
bool number(std::istringstream& tokens, std::uint64_t& value) {
  std::string token;
  if (!(tokens >> token)) return false;
  const auto r =
      std::from_chars(token.data(), token.data() + token.size(), value);
  return r.ec == std::errc{} && r.ptr == token.data() + token.size();
}
std::span<const std::uint8_t> binary(std::string_view value) {
  return {reinterpret_cast<const std::uint8_t*>(value.data()), value.size()};
}
std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab);
  const auto decoded = decode_hex(frame.substr(tab + 1));
  if (!decoded) return "invalid_artifact";
  const std::string_view payload = *decoded;
  if (op == "sha256" || op == "sha256_chunks" || op == "hmac_sha256") {
    std::expected<crypto::Digest, crypto::Error> digest =
        std::unexpected(crypto::Error::InvalidState);
    if (op == "sha256")
      digest = crypto::sha256(binary(payload));
    else {
      const auto newline = payload.find('\n');
      if (newline == std::string_view::npos) return "invalid_artifact";
      std::istringstream header(std::string(payload.substr(0, newline)));
      std::uint64_t n{};
      std::string extra;
      if (!number(header, n) || (header >> extra)) return "invalid_artifact";
      const auto raw = payload.substr(newline + 1);
      if (op == "hmac_sha256") {
        if (n > raw.size()) return "invalid_artifact";
        const auto length = static_cast<std::size_t>(n);
        digest = crypto::hmac_sha256(binary(raw.substr(0, length)),
                                     binary(raw.substr(length)));
      } else {
        if (!n || n > 32768) return "invalid_artifact";
        auto state = crypto::Sha256::create();
        if (!state) return "crypto_failure";
        for (std::size_t offset = 0; offset < raw.size();) {
          const auto length =
              std::min(static_cast<std::size_t>(n), raw.size() - offset);
          if (!state->update(binary(raw.substr(offset, length))))
            return "crypto_failure";
          offset += length;
        }
        digest = state->finish();
      }
    }
    if (!digest) return "crypto_failure";
    const auto hex = crypto::lower_hex(*digest);
    return hex ? "ok\t" + *hex : "crypto_failure";
  }
  if (op == "response_check") {
    const auto newline = payload.find('\n');
    if (newline == std::string_view::npos) return "invalid_artifact";
    std::istringstream header(std::string(payload.substr(0, newline)));
    std::uint64_t now{}, length{};
    std::string extra;
    if (!number(header, now) || !number(header, length) || (header >> extra))
      return "invalid_artifact";
    const auto raw = payload.substr(newline + 1);
    if (length > raw.size()) return "invalid_artifact";
    const auto request_size = static_cast<std::size_t>(length);
    const auto response_size = raw.size() - request_size;
    // Exact allocations leave sanitizer redzones at BOTH parser boundaries;
    // std::string spare capacity is not instrumented by Apple libc++.
    const auto request = std::make_unique_for_overwrite<char[]>(request_size);
    const auto response = std::make_unique_for_overwrite<char[]>(response_size);
    std::ranges::copy(raw.substr(0, request_size), request.get());
    std::ranges::copy(raw.substr(request_size), response.get());
    const auto checked = check_response({request.get(), request_size},
                                        {response.get(), response_size}, now);
    if (!checked) return std::string(error_label(checked.error()));
    const auto value = checked->value_bytes();
    return value ? "ok\t" + encode_hex(*value) : "invalid_artifact";
  }
  if (op == "response_new") {
    std::istringstream tokens{std::string(payload)};
    std::string id, hash, kind, extra;
    ResponseInputs value;
    if (!(tokens >> id >> hash) || !number(tokens, value.issued_at) ||
        !number(tokens, value.expires_at) || !(tokens >> kind))
      return "invalid_artifact";
    const auto text = [](const std::string& hex) {
      return hex == "-" ? std::optional<std::string>{""} : decode_hex(hex);
    };
    const auto id_bytes = text(id), hash_bytes = text(hash);
    if (!id_bytes || !hash_bytes) return "invalid_artifact";
    value.request_id = *id_bytes;
    value.request_sha256 = *hash_bytes;
    if (kind == "baseline")
      value.decision = Baseline{};
    else if (kind == "needs_more_measurement")
      value.decision = NeedsMoreMeasurement{};
    else if (kind == "refusal")
      value.decision = Refusal{};
    else if (kind == "proposed_trial") {
      std::string name;
      if (!(tokens >> name)) return "invalid_artifact";
      bool found = false;
      for (const auto b : {Bundle::Baseline, Bundle::RescoreFusion,
                           Bundle::RowPacking, Bundle::Composed}) {
        if (label(b) == name) {
          value.decision = ProposedTrial{b};
          found = true;
          break;
        }
      }
      if (!found) return "invalid_artifact";
    } else
      return "invalid_artifact";
    if (tokens >> extra) return "invalid_artifact";
    const auto bytes = serialize_value(value);
    return bytes ? "ok\t" + encode_hex(*bytes) : "invalid_artifact";
  }
  return "invalid_artifact";
}
}  // namespace
int main() {
  try {
    std::string frame;
    char byte{};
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
    std::cerr << "m2c_driver_failure\n";
    return 1;
  }
}
