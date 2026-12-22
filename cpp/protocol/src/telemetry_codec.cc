#include "telemetry_json.h"
namespace akavion::protocol::telemetry {
template <typename T>
std::expected<T, Error> decode_value(std::string_view bytes) {
  return detail::decode<T>(bytes, std::numeric_limits<std::size_t>::max(),
                           false);
}
template <typename T>
std::expected<std::string, Error> serialize_value(const T& value) {
  return detail::encode(value, std::numeric_limits<std::size_t>::max());
}
template std::expected<EventSchema, Error> decode_value<EventSchema>(
    std::string_view);
template std::expected<BatchSchema, Error> decode_value<BatchSchema>(
    std::string_view);
template std::expected<OutboxHealthSchema, Error>
    decode_value<OutboxHealthSchema>(std::string_view);
template std::expected<OutboxWriter, Error> decode_value<OutboxWriter>(
    std::string_view);
template std::expected<ConsentVersion, Error> decode_value<ConsentVersion>(
    std::string_view);
template std::expected<ConsentCategory, Error> decode_value<ConsentCategory>(
    std::string_view);
template std::expected<Kind, Error> decode_value<Kind>(std::string_view);
template std::expected<Mode, Error> decode_value<Mode>(std::string_view);
template std::expected<ObservedFramework, Error>
    decode_value<ObservedFramework>(std::string_view);
template std::expected<SdkVersion, Error> decode_value<SdkVersion>(
    std::string_view);
template std::expected<ExecutedStrategy, Error> decode_value<ExecutedStrategy>(
    std::string_view);
template std::expected<Role, Error> decode_value<Role>(std::string_view);
template std::expected<WorkerKind, Error> decode_value<WorkerKind>(
    std::string_view);
template std::expected<Phase, Error> decode_value<Phase>(std::string_view);
template std::expected<TimingBasis, Error> decode_value<TimingBasis>(
    std::string_view);
template std::expected<FailureCode, Error> decode_value<FailureCode>(
    std::string_view);
template std::expected<NativeReason, Error> decode_value<NativeReason>(
    std::string_view);
template std::expected<FallbackReason, Error> decode_value<FallbackReason>(
    std::string_view);
template std::expected<TerminalStatus, Error> decode_value<TerminalStatus>(
    std::string_view);
template std::expected<Coverage, Error> decode_value<Coverage>(
    std::string_view);
template std::expected<AllocationSource, Error> decode_value<AllocationSource>(
    std::string_view);
template std::expected<RateSource, Error> decode_value<RateSource>(
    std::string_view);
template std::expected<AccountingBasis, Error> decode_value<AccountingBasis>(
    std::string_view);
template std::expected<Nonfinite, Error> decode_value<Nonfinite>(
    std::string_view);
template std::expected<Rejection, Error> decode_value<Rejection>(
    std::string_view);
template std::expected<MetricId, Error> decode_value<MetricId>(
    std::string_view);
template std::expected<GpuKey, Error> decode_value<GpuKey>(std::string_view);
template std::expected<FiniteMetric, Error> decode_value<FiniteMetric>(
    std::string_view);
template std::expected<MetricValue, Error> decode_value<MetricValue>(
    std::string_view);
template std::expected<StrategyRef, Error> decode_value<StrategyRef>(
    std::string_view);
template std::expected<Consent, Error> decode_value<Consent>(std::string_view);
template std::expected<RunStarted, Error> decode_value<RunStarted>(
    std::string_view);
template std::expected<Registration, Error> decode_value<Registration>(
    std::string_view);
template std::expected<Metric, Error> decode_value<Metric>(std::string_view);
template std::expected<EmitterStarted, Error> decode_value<EmitterStarted>(
    std::string_view);
template std::expected<Heartbeat, Error> decode_value<Heartbeat>(
    std::string_view);
template std::expected<Metrics, Error> decode_value<Metrics>(std::string_view);
template std::expected<Eval, Error> decode_value<Eval>(std::string_view);
template std::expected<Failure, Error> decode_value<Failure>(std::string_view);
template std::expected<VisibleGpuGroup, Error> decode_value<VisibleGpuGroup>(
    std::string_view);
template std::expected<GpuVisibility, Error> decode_value<GpuVisibility>(
    std::string_view);
template std::expected<BoundGpu, Error> decode_value<BoundGpu>(
    std::string_view);
template std::expected<GpuBinding, Error> decode_value<GpuBinding>(
    std::string_view);
template std::expected<ProcessInterval, Error> decode_value<ProcessInterval>(
    std::string_view);
template std::expected<RunEnded, Error> decode_value<RunEnded>(
    std::string_view);
template std::expected<Progress, Error> decode_value<Progress>(
    std::string_view);
template std::expected<OutboxDrops, Error> decode_value<OutboxDrops>(
    std::string_view);
template std::expected<OutboxHealth, Error> decode_value<OutboxHealth>(
    std::string_view);
template std::expected<std::string, Error> serialize_value<EventSchema>(
    const EventSchema&);
template std::expected<std::string, Error> serialize_value<BatchSchema>(
    const BatchSchema&);
template std::expected<std::string, Error> serialize_value<OutboxHealthSchema>(
    const OutboxHealthSchema&);
template std::expected<std::string, Error> serialize_value<OutboxWriter>(
    const OutboxWriter&);
template std::expected<std::string, Error> serialize_value<ConsentVersion>(
    const ConsentVersion&);
template std::expected<std::string, Error> serialize_value<ConsentCategory>(
    const ConsentCategory&);
template std::expected<std::string, Error> serialize_value<Kind>(const Kind&);
template std::expected<std::string, Error> serialize_value<Mode>(const Mode&);
template std::expected<std::string, Error> serialize_value<ObservedFramework>(
    const ObservedFramework&);
template std::expected<std::string, Error> serialize_value<SdkVersion>(
    const SdkVersion&);
template std::expected<std::string, Error> serialize_value<ExecutedStrategy>(
    const ExecutedStrategy&);
template std::expected<std::string, Error> serialize_value<Role>(const Role&);
template std::expected<std::string, Error> serialize_value<WorkerKind>(
    const WorkerKind&);
template std::expected<std::string, Error> serialize_value<Phase>(const Phase&);
template std::expected<std::string, Error> serialize_value<TimingBasis>(
    const TimingBasis&);
template std::expected<std::string, Error> serialize_value<FailureCode>(
    const FailureCode&);
template std::expected<std::string, Error> serialize_value<NativeReason>(
    const NativeReason&);
template std::expected<std::string, Error> serialize_value<FallbackReason>(
    const FallbackReason&);
template std::expected<std::string, Error> serialize_value<TerminalStatus>(
    const TerminalStatus&);
template std::expected<std::string, Error> serialize_value<Coverage>(
    const Coverage&);
template std::expected<std::string, Error> serialize_value<AllocationSource>(
    const AllocationSource&);
template std::expected<std::string, Error> serialize_value<RateSource>(
    const RateSource&);
template std::expected<std::string, Error> serialize_value<AccountingBasis>(
    const AccountingBasis&);
template std::expected<std::string, Error> serialize_value<Nonfinite>(
    const Nonfinite&);
template std::expected<std::string, Error> serialize_value<Rejection>(
    const Rejection&);
template std::expected<std::string, Error> serialize_value<MetricId>(
    const MetricId&);
template std::expected<std::string, Error> serialize_value<GpuKey>(
    const GpuKey&);
template std::expected<std::string, Error> serialize_value<FiniteMetric>(
    const FiniteMetric&);
template std::expected<std::string, Error> serialize_value<MetricValue>(
    const MetricValue&);
template std::expected<std::string, Error> serialize_value<TaggedMetric>(
    const TaggedMetric&);
template std::expected<std::string, Error> serialize_value<StrategyRef>(
    const StrategyRef&);
template std::expected<std::string, Error> serialize_value<Consent>(
    const Consent&);
template std::expected<std::string, Error> serialize_value<RunStarted>(
    const RunStarted&);
template std::expected<std::string, Error> serialize_value<Registration>(
    const Registration&);
template std::expected<std::string, Error> serialize_value<Metric>(
    const Metric&);
template std::expected<std::string, Error> serialize_value<EmitterStarted>(
    const EmitterStarted&);
template std::expected<std::string, Error> serialize_value<Heartbeat>(
    const Heartbeat&);
template std::expected<std::string, Error> serialize_value<Metrics>(
    const Metrics&);
template std::expected<std::string, Error> serialize_value<Eval>(const Eval&);
template std::expected<std::string, Error> serialize_value<Failure>(
    const Failure&);
template std::expected<std::string, Error> serialize_value<VisibleGpuGroup>(
    const VisibleGpuGroup&);
template std::expected<std::string, Error> serialize_value<GpuVisibility>(
    const GpuVisibility&);
template std::expected<std::string, Error> serialize_value<BoundGpu>(
    const BoundGpu&);
template std::expected<std::string, Error> serialize_value<GpuBinding>(
    const GpuBinding&);
template std::expected<std::string, Error> serialize_value<ProcessInterval>(
    const ProcessInterval&);
template std::expected<std::string, Error> serialize_value<RunEnded>(
    const RunEnded&);
template std::expected<std::string, Error> serialize_value<Progress>(
    const Progress&);
template std::expected<std::string, Error> serialize_value<OutboxDrops>(
    const OutboxDrops&);
template std::expected<std::string, Error> serialize_value<OutboxHealth>(
    const OutboxHealth&);
template std::expected<std::string, Error> serialize_value<EventBody>(
    const EventBody&);
template std::expected<std::string, Error> serialize_value<RunEvent>(
    const RunEvent&);
template std::expected<std::string, Error> serialize_value<EventBatch>(
    const EventBatch&);
}  // namespace akavion::protocol::telemetry
