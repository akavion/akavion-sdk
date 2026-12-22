#include "akavion/protocol/execution_training.h"

#include "execution_training_json.h"
namespace akavion::protocol::execution {
std::string_view label(TrainingStatus value) noexcept {
  switch (value) {
    case TrainingStatus::Complete:
      return "complete";
    case TrainingStatus::StaticFusionRefused:
      return "static_fusion_refused";
    case TrainingStatus::RefusedBeforeUpdate:
      return "refused_before_update";
    case TrainingStatus::FailedPartial:
      return "failed_partial";
  }
  return {};
}
std::expected<TrainingRecord, Error> decode_training_record_v2(
    std::string_view bytes) {
  return m2g4::detail::decode<TrainingRecord>(bytes);
}
std::expected<TrainingStatus, Error> decode_training_status(
    std::string_view bytes) {
  return m2g4::detail::decode<TrainingStatus>(bytes);
}
std::expected<std::string, Error> serialize_value(const TrainingRecord& value) {
  return m2g4::detail::serialize(value);
}
std::expected<std::string, Error> serialize_value(TrainingStatus value) {
  return m2g4::detail::serialize(value);
}
}  // namespace akavion::protocol::execution
