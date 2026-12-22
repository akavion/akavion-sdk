// Development-only bounded M2d2 public qualification API driver.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "akavion/protocol/qualification.h"
#include "qualification_fixture.h"
namespace {
using namespace akavion::protocol::qualification;
std::optional<std::string> decode_hex(std::string_view text) {
  if (text.size() % 2 != 0) return std::nullopt;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string result;
  for (std::size_t i = 0; i < text.size(); i += 2) {
    const auto hi = digit(text[i]), lo = digit(text[i + 1]);
    if (hi < 0 || lo < 0) return std::nullopt;
    result += static_cast<char>(hi * 16 + lo);
  }
  return result;
}
std::string encode_hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    result += digits[b >> 4];
    result += digits[b & 15];
  }
  return result;
}

std::string output(const auto& value) {
  const auto encoded = serialize_value(value);
  return encoded ? "ok\t" + encode_hex(*encoded) : "invalid_artifact";
}
std::string dto(const auto& result) {
  if (!result) return "invalid_artifact";
  auto out = output(*result);
  using T = typename std::remove_cvref_t<decltype(result)>::value_type;
  if constexpr (std::is_same_v<T, Contract> || std::is_same_v<T, Summary>)
    out += result->validate() ? "\tvalid" : "\tinvalid";
  return out;
}
std::uint64_t read_u64(std::string_view bytes) {
  std::uint64_t result = 0;
  for (std::size_t i = 0; i < 8; ++i)
    result |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]))
              << (8 * i);
  return result;
}
std::optional<std::pair<std::string_view, std::string_view>> split(
    std::string_view bytes) {
  if (bytes.size() < 4) return std::nullopt;
  std::uint32_t n = 0;
  for (std::size_t i = 0; i < 4; ++i)
    n |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i]))
         << (8 * i);
  if (n > bytes.size() - 4) return std::nullopt;
  return std::pair{bytes.substr(4, n), bytes.substr(4 + n)};
}
std::string bound_reply(std::string_view timing, std::string_view summary) {
  const auto t = std::make_unique_for_overwrite<char[]>(timing.size());
  const auto s = std::make_unique_for_overwrite<char[]>(summary.size());
  std::ranges::copy(timing, t.get());
  std::ranges::copy(summary, s.get());
  auto value = parse_bound({t.get(), timing.size()}, {s.get(), summary.size()});
  if (!value) return "invalid_artifact";
  const auto canonical = serialize_value(value->summary());
  if (!canonical) return "invalid_artifact";
  std::string out = "ok\t" + encode_hex(*canonical) + "\t" +
                    std::to_string(value->deadline_seconds());
  for (const auto& pair : value->pairs())
    out += " " + std::string(label(pair.order)) + " " +
           std::to_string(pair.baseline_ns) + " " +
           std::to_string(pair.candidate_ns);
  return out;
}
std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab);
  const auto payload = decode_hex(frame.substr(tab + 1));
  if (!payload) return "invalid_artifact";
  const auto storage = std::make_unique_for_overwrite<char[]>(payload->size());
  std::ranges::copy(*payload, storage.get());
  const std::string_view bytes{storage.get(), payload->size()};
  if (op == "qual_contract") {
    const auto v = Contract::parse(bytes);
    return v ? output(*v) : "invalid_artifact";
  }
  if (op == "qual_projection") {
    const auto v = decode_value<Contract>(bytes);
    return v ? output(public_contract(*v)) : "invalid_artifact";
  }
  if (op == "qual_summary") {
    const auto v = Summary::parse(bytes);
    return v ? output(*v) : "invalid_artifact";
  }
  if (op == "qual_ppm") {
    if (bytes.size() != 24) return "invalid_artifact";
    const auto v = pair_saving_ppm(read_u64(bytes), read_u64(bytes.substr(8)),
                                   read_u64(bytes.substr(16)));
    return "ok\t" + (v ? std::to_string(*v) : "null");
  }
  if (op == "qual_bound") {
    const auto parts = split(bytes);
    return parts ? bound_reply(parts->second, parts->first)
                 : "invalid_artifact";
  }
  if (op == "qual_fixed_timing") return bound_reply(bytes, m2d2_test::summary);
  if (op == "qual_positive") {
    if (bytes == "not_applicable")
      return positive(Verdict::NotApplicable) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "invalid_controls")
      return positive(Verdict::InvalidControls) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "controls_valid")
      return positive(Verdict::ControlsValid) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "insufficient_coverage")
      return positive(Verdict::InsufficientCoverage) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "candidate_nondeterministic")
      return positive(Verdict::CandidateNondeterministic) ? "ok\ttrue"
                                                          : "ok\tfalse";
    if (bytes == "unmeasured_state_drift")
      return positive(Verdict::UnmeasuredStateDrift) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "out_of_declared_bound")
      return positive(Verdict::OutOfDeclaredBound) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "bitwise_equal")
      return positive(Verdict::BitwiseEqual) ? "ok\ttrue" : "ok\tfalse";
    if (bytes == "within_declared_bound")
      return positive(Verdict::WithinDeclaredBound) ? "ok\ttrue" : "ok\tfalse";
    return "invalid_artifact";
  }
  if (op == "qual_weight_sync") {
    if (bytes == "null")
      return "ok\t" + std::string(label(weight_sync_for_engine(std::nullopt)));
    if (bytes == "peft_out_of_place")
      return "ok\t" + std::string(label(weight_sync_for_engine(
                          akavion::protocol::profile::EngineWeightSync::
                              PeftOutOfPlace)));
    return "invalid_artifact";
  }
  if (op == "qual_dto_Numerics") return dto(decode_value<Numerics>(bytes));
  if (op == "qual_dto_Contract") return dto(decode_value<Contract>(bytes));
  if (op == "qual_dto_PublicContract")
    return dto(decode_value<PublicContract>(bytes));
  if (op == "qual_dto_Scope") return dto(decode_value<Scope>(bytes));
  if (op == "qual_dto_Applicability")
    return dto(decode_value<Applicability>(bytes));
  if (op == "qual_dto_Controls") return dto(decode_value<Controls>(bytes));
  if (op == "qual_dto_Triple") return dto(decode_value<Triple>(bytes));
  if (op == "qual_dto_Candidate") return dto(decode_value<Candidate>(bytes));
  if (op == "qual_dto_Timing") return dto(decode_value<Timing>(bytes));
  if (op == "qual_dto_Cost") return dto(decode_value<Cost>(bytes));
  if (op == "qual_dto_Cleanup") return dto(decode_value<Cleanup>(bytes));
  if (op == "qual_dto_Summary") return dto(decode_value<Summary>(bytes));
  if (op == "qual_dto_PairDuration")
    return dto(decode_value<PairDuration>(bytes));
  if (op == "qual_dto_PairDurations")
    return dto(decode_value<PairDurations>(bytes));
  if (op == "qual_dto_TimingEvidence")
    return dto(decode_value<TimingEvidence>(bytes));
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
    std::cerr << "m2d_qualification_driver_failure\n";
    return 1;
  }
}
