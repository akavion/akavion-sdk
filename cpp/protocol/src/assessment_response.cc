#include "akavion/protocol/assessment_response.h"

#include "assessment_response_json.h"
namespace akavion::protocol::assessment {
namespace d = assessment_response_detail;
template <class T>
std::expected<T, Error> decode_response_value(std::string_view bytes) {
  return d::decode<T>(bytes);
}
template <class T>
std::expected<std::string, Error> serialize_response_value(const T& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> Response::to_bytes() const {
  if (schema != ResponseSchema::V1) return d::invalid;
  auto b = d::serialize(*this);
  if (!b) return d::invalid;
  b->push_back('\n');
  if (b->size() > max_response_bytes) return d::invalid;
  return b;
}
std::expected<std::string, Error> ResponseV2::to_bytes() const {
  auto b = d::serialize(*this);
  if (!b) return d::invalid;
  b->push_back('\n');
  if (b->size() > max_response_bytes) return d::invalid;
  return b;
}
ResponseV2 ResponseV2::from_response(Response r, measurement::Measurement m) {
  return {ResponseSchema::V2,
          std::move(r.request_id),
          std::move(r.request_sha256),
          r.issued_at,
          r.expires_at,
          r.evidence,
          r.authority,
          r.contract,
          r.decision,
          r.input,
          r.candidates,
          r.calibration,
          r.sessions,
          m};
}
#define API(T)                                                                 \
  template std::expected<T, Error> decode_response_value<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_response_value<T>(      \
      const T&);
API(BaselineReason)
API(BindingMismatch)
API(ProfileContradiction)
API(NumericalMismatch)
API(RuleClassification)
API(NotEvaluated)
API(TimeToScore)
API(CostCompleteness)
API(ProgressScope)
API(UnavailableTiming)
API(ResponseSchema)
API(Evidence)
API(Authority)
API(AlgorithmIr)
API(Relaxations)
API(Comparison)
API(Implementation)
API(ProductPath)
API(Attestation)
API(GpuTime)
API(DeviceOccupancy)
API(InputRefusal)
API(SessionRefusal)
API(SessionAttestation)
API(SessionIdentity)
API(Deduplication)
API(SessionBinding)
API(HostWall)
API(SessionCompleteness)
API(NotRecorded)
API(Decision)
API(InputStatus)
API(NumericalScope)
API(PerformanceScope)
API(AbsoluteTiming)
API(Status)
API(Sessions)
API(Contract)
API(SessionScopes)
API(KindTotals)
API(CalibrationTally)
API(Slot)
API(Candidates)
API(Decimal)
API(Response)
API(ResponseV2)
API(measurement::ScreenKind)
API(measurement::Screen)
API(measurement::Proposal)
API(measurement::Measurement)
#undef API
}  // namespace akavion::protocol::assessment
