// M2h3 bounded development transport derived from historical_run_driver.h.
#pragma once
#include <charconv>

#include "akavion/protocol/assessment_response.h"
namespace akavion::protocol::assessment_response_test {
namespace d {
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
}
namespace a = assessment;
inline constexpr std::size_t max_argument = 131073;
inline constexpr std::size_t max_arguments = 6;
inline constexpr std::size_t max_frame = 2 * max_argument * max_arguments + 512;
inline std::string hex(std::string_view b) {
  constexpr std::string_view h = "0123456789abcdef";
  std::string out;
  out.reserve(b.size() * 2);
  for (const char v : b) {
    const auto c = static_cast<unsigned char>(v);
    out += h[c >> 4];
    out += h[c & 15];
  }
  return out;
}
inline std::expected<std::string, Error> unhex(std::string_view b) {
  if (b.size() % 2 != 0 || b.size() / 2 > max_argument) return d::invalid;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string out;
  out.reserve(b.size() / 2);
  for (std::size_t i = 0; i < b.size(); i += 2) {
    const auto a = digit(b[i]), c = digit(b[i + 1]);
    if (a < 0 || c < 0) return d::invalid;
    out += static_cast<char>(a * 16 + c);
  }
  return out;
}
inline std::string bytes(const std::expected<std::string, Error>& b) {
  return b ? "ok\t" + hex(*b) : std::string(error_label(b.error()));
}

template <class T>
std::string dto(const std::expected<T, Error>& v) {
  return v ? bytes(a::serialize_response_value(*v))
           : std::string(error_label(v.error()));
}
inline std::string advice(const a::Advice& v) {
  auto r = a::serialize_response_value(v.response());
  if (!r) return std::string(error_label(r.error()));
  std::string m = "null";
  if (v.measurement()) {
    auto b = a::serialize_response_value(*v.measurement());
    if (!b) return std::string(error_label(b.error()));
    m = std::move(*b);
  }
  return bytes(std::expected<std::string, Error>{"[" + *r + "," + m + "]"});
}
inline std::string execute(std::string_view op, std::uint64_t now,
                           const std::vector<std::string>& args) {
  if (args.empty()) return "helper_invalid";
  if ((op.starts_with("raw_") || op == "to_bytes" || op == "to_bytes_v2" ||
       op == "decimal_value") &&
      args.size() != 1)
    return "helper_invalid";
  if (op == "raw_BaselineReason")
    return dto(a::decode_response_value<a::BaselineReason>(args[0]));
  if (op == "raw_BindingMismatch")
    return dto(a::decode_response_value<a::BindingMismatch>(args[0]));
  if (op == "raw_ProfileContradiction")
    return dto(a::decode_response_value<a::ProfileContradiction>(args[0]));
  if (op == "raw_NumericalMismatch")
    return dto(a::decode_response_value<a::NumericalMismatch>(args[0]));
  if (op == "raw_RuleClassification")
    return dto(a::decode_response_value<a::RuleClassification>(args[0]));
  if (op == "raw_NotEvaluated")
    return dto(a::decode_response_value<a::NotEvaluated>(args[0]));
  if (op == "raw_TimeToScore")
    return dto(a::decode_response_value<a::TimeToScore>(args[0]));
  if (op == "raw_CostCompleteness")
    return dto(a::decode_response_value<a::CostCompleteness>(args[0]));
  if (op == "raw_ProgressScope")
    return dto(a::decode_response_value<a::ProgressScope>(args[0]));
  if (op == "raw_UnavailableTiming")
    return dto(a::decode_response_value<a::UnavailableTiming>(args[0]));
  if (op == "raw_ResponseSchema")
    return dto(a::decode_response_value<a::ResponseSchema>(args[0]));
  if (op == "raw_Evidence")
    return dto(a::decode_response_value<a::Evidence>(args[0]));
  if (op == "raw_Authority")
    return dto(a::decode_response_value<a::Authority>(args[0]));
  if (op == "raw_AlgorithmIr")
    return dto(a::decode_response_value<a::AlgorithmIr>(args[0]));
  if (op == "raw_Relaxations")
    return dto(a::decode_response_value<a::Relaxations>(args[0]));
  if (op == "raw_Comparison")
    return dto(a::decode_response_value<a::Comparison>(args[0]));
  if (op == "raw_Implementation")
    return dto(a::decode_response_value<a::Implementation>(args[0]));
  if (op == "raw_ProductPath")
    return dto(a::decode_response_value<a::ProductPath>(args[0]));
  if (op == "raw_Attestation")
    return dto(a::decode_response_value<a::Attestation>(args[0]));
  if (op == "raw_GpuTime")
    return dto(a::decode_response_value<a::GpuTime>(args[0]));
  if (op == "raw_DeviceOccupancy")
    return dto(a::decode_response_value<a::DeviceOccupancy>(args[0]));
  if (op == "raw_InputRefusal")
    return dto(a::decode_response_value<a::InputRefusal>(args[0]));
  if (op == "raw_SessionRefusal")
    return dto(a::decode_response_value<a::SessionRefusal>(args[0]));
  if (op == "raw_SessionAttestation")
    return dto(a::decode_response_value<a::SessionAttestation>(args[0]));
  if (op == "raw_SessionIdentity")
    return dto(a::decode_response_value<a::SessionIdentity>(args[0]));
  if (op == "raw_Deduplication")
    return dto(a::decode_response_value<a::Deduplication>(args[0]));
  if (op == "raw_SessionBinding")
    return dto(a::decode_response_value<a::SessionBinding>(args[0]));
  if (op == "raw_HostWall")
    return dto(a::decode_response_value<a::HostWall>(args[0]));
  if (op == "raw_SessionCompleteness")
    return dto(a::decode_response_value<a::SessionCompleteness>(args[0]));
  if (op == "raw_NotRecorded")
    return dto(a::decode_response_value<a::NotRecorded>(args[0]));
  if (op == "raw_Decimal")
    return dto(a::decode_response_value<a::Decimal>(args[0]));
  if (op == "raw_Contract")
    return dto(a::decode_response_value<a::Contract>(args[0]));
  if (op == "raw_SessionScopes")
    return dto(a::decode_response_value<a::SessionScopes>(args[0]));
  if (op == "raw_KindTotals")
    return dto(a::decode_response_value<a::KindTotals>(args[0]));
  if (op == "raw_CalibrationTally")
    return dto(a::decode_response_value<a::CalibrationTally>(args[0]));
  if (op == "raw_Decision")
    return dto(a::decode_response_value<a::Decision>(args[0]));
  if (op == "raw_InputStatus")
    return dto(a::decode_response_value<a::InputStatus>(args[0]));
  if (op == "raw_NumericalScope")
    return dto(a::decode_response_value<a::NumericalScope>(args[0]));
  if (op == "raw_PerformanceScope")
    return dto(a::decode_response_value<a::PerformanceScope>(args[0]));
  if (op == "raw_AbsoluteTiming")
    return dto(a::decode_response_value<a::AbsoluteTiming>(args[0]));
  if (op == "raw_Status")
    return dto(a::decode_response_value<a::Status>(args[0]));
  if (op == "raw_ProfileContradiction")
    return dto(a::decode_response_value<a::ProfileContradiction>(args[0]));
  if (op == "raw_Sessions")
    return dto(a::decode_response_value<a::Sessions>(args[0]));
  if (op == "raw_Slot") return dto(a::decode_response_value<a::Slot>(args[0]));
  if (op == "raw_Candidates")
    return dto(a::decode_response_value<a::Candidates>(args[0]));
  if (op == "raw_Response")
    return dto(a::decode_response_value<a::Response>(args[0]));
  if (op == "raw_ResponseV2")
    return dto(a::decode_response_value<a::ResponseV2>(args[0]));
  if (op == "raw_Response")
    return dto(a::decode_response_value<a::Response>(args[0]));
  if (op == "raw_ResponseV2")
    return dto(a::decode_response_value<a::ResponseV2>(args[0]));
  if (op == "raw_measurement_ScreenKind")
    return dto(a::decode_response_value<a::measurement::ScreenKind>(args[0]));
  if (op == "raw_measurement_Screen")
    return dto(a::decode_response_value<a::measurement::Screen>(args[0]));
  if (op == "raw_measurement_Proposal")
    return dto(a::decode_response_value<a::measurement::Proposal>(args[0]));
  if (op == "raw_measurement_Measurement")
    return dto(a::decode_response_value<a::measurement::Measurement>(args[0]));

  if (op == "decimal_new")
    return dto(std::expected<a::Decimal, Error>{a::Decimal(now)});
  if (op == "decimal_value") {
    auto v = a::decode_response_value<a::Decimal>(args[0]);
    return v ? "ok\t" + std::to_string(v->value())
             : std::string(error_label(v.error()));
  }
  if (op == "to_bytes") {
    auto r = a::decode_response_value<a::Response>(args[0]);
    return r ? bytes(r->to_bytes()) : std::string(error_label(r.error()));
  }
  if (op == "to_bytes_v2") {
    auto r = a::decode_response_value<a::ResponseV2>(args[0]);
    return r ? bytes(r->to_bytes()) : std::string(error_label(r.error()));
  }
  if (op == "from_response" && args.size() == 2) {
    auto r = a::decode_response_value<a::Response>(args[0]);
    auto m = a::decode_response_value<a::measurement::Measurement>(args[1]);
    if (!r || !m) return "invalid_artifact";
    return dto(std::expected<a::ResponseV2, Error>{
        a::ResponseV2::from_response(std::move(*r), *m)});
  }
  if ((op == "check" || op == "copy") && args.size() == 2) {
    auto v = a::check_response(args[0], args[1], now);
    if (!v) return std::string(error_label(v.error()));
    auto copy = *v;
    v = std::unexpected(Error::InvalidArtifact);
    return advice(copy);
  }
  return "helper_invalid";
}
inline std::string reply(std::string_view line) {
  auto tab = line.find('\t');
  if (tab == std::string_view::npos || tab > 64) return "helper_invalid";
  auto op = line.substr(0, tab);
  line.remove_prefix(tab + 1);
  tab = line.find('\t');
  if (tab == std::string_view::npos) return "helper_invalid";
  std::uint64_t now{};
  auto n = line.substr(0, tab);
  auto result = std::from_chars(n.data(), n.data() + n.size(), now);
  if (result.ec != std::errc{} || result.ptr != n.data() + n.size())
    return "helper_invalid";
  line.remove_prefix(tab + 1);
  std::vector<std::string> args;
  for (;;) {
    tab = line.find('\t');
    auto v = unhex(line.substr(0, tab));
    if (!v || args.size() == max_arguments) return "helper_invalid";
    args.push_back(std::move(*v));
    if (tab == std::string_view::npos) break;
    line.remove_prefix(tab + 1);
  }
  return execute(op, now, args);
}
}  // namespace akavion::protocol::assessment_response_test
