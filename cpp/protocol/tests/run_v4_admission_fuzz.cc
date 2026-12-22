// Bounded pure CPU local hook. No network/filesystem/clocks/threads/private
// code.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "run_v4_admission_driver.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  namespace v = akavion::protocol::run_v4;
  namespace t = akavion::protocol::m2f4_test;
  if (size == 0 || size > 147475) return 0;
  // Bytewise selection: no aliasing/alignment-sensitive integer loads.
  const std::string_view payload{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
  switch (data[0] % 4) {
    case 0: {
      if (payload.size() > v::max_response_dto_bytes) return 0;
      const auto response = v::decode_response(payload);
      if (response) {
        const auto bytes = v::serialize_value(*response);
        if (!bytes || v::decode_response(*bytes) != response) std::abort();
        const auto wire = response->to_bytes();
        if (wire &&
            (*wire != *bytes + "\n" || wire->size() > v::max_response_bytes))
          std::abort();
      }
      break;
    }
    case 1: {
      if (payload.size() > t::cap("admitted")) return 0;
      auto plan = t::admission(payload);
      if (plan) {
        auto moved = std::move(*plan);
        const auto request = moved.request().to_bytes();
        const auto response = moved.response().to_bytes();
        if (!request || !response) std::abort();
        const auto audit = moved.audit();
        // Recoverable native crypto failure is a refusal, not a fuzz finding.
        if (audit && !v::serialize_value(*audit)) std::abort();
      }
      break;
    }
    case 2: {
      // Typed writer also reaches invalid native strings/forged enum values.
      if (payload.size() > v::max_response_bytes) return 0;
      v::ResponseV4 response{};
      response.request_id = std::string(payload);
      response.request_sha256 = "not-semantic";
      response.issued_at = UINT64_MAX;
      response.expires_at = 0;
      response.reason = static_cast<v::ReasonV4>(data[0]);
      const auto wire = response.to_bytes();
      const auto compact = v::serialize_value(response);
      if (wire && (!compact || *wire != *compact + "\n" ||
                   wire->size() > v::max_response_bytes))
        std::abort();
      break;
    }
    case 3: {
      if (payload.size() > v::max_response_dto_bytes) return 0;
      const auto benefit = v::decode_admission_scalar<v::BenefitV4>(payload);
      if (benefit) {
        const auto compact = v::serialize_value(*benefit);
        if (!compact || *compact != "\"not_forecast\"") std::abort();
      }
      break;
    }
    default:
      std::abort();  // Byte modulo four cannot reach another branch.
  }
  return 0;
}
