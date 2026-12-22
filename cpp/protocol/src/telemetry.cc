#include <cmath>
#include <span>

#include "akavion/protocol/crypto.h"
#include "telemetry_json.h"
namespace akavion::protocol::telemetry {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
template <typename T>
bool contains(const std::vector<T>& values, const T& value) {
  return std::ranges::find(values, value) != values.end();
}
template <typename T, typename F>
bool unique_by(const std::vector<T>& values, F key) {
  for (std::size_t i = 0; i < values.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (key(values[i]) == key(values[j])) return false;
  return true;
}
template <typename T>
bool unique(const std::vector<T>& values) {
  return unique_by(values, [](const auto& v) -> const auto& { return v; });
}
bool hex(std::string_view v, std::size_t size) {
  return v.size() == size && std::ranges::all_of(v, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool valid_metrics(const std::vector<Metric>& values) {
  return !values.empty() && values.size() <= max_metrics &&
         unique_by(values, [](const auto& m) -> const auto& { return m.id; }) &&
         std::ranges::all_of(values, [](const auto& m) {
           if (auto f = std::get_if<FiniteMetric>(&m.value))
             return f->as_f64().has_value();
           return true;
         });
}
Registration registration_from(const RunStarted& b, const UuidV4& emitter) {
  return Registration{emitter,
                      b.mode,
                      b.framework,
                      b.coverage,
                      b.sdk_version,
                      b.adapter_version,
                      b.runtime_version,
                      b.strategy,
                      b.authorization_id,
                      b.fallback_reason,
                      b.horizon_steps,
                      b.role,
                      b.world_size,
                      b.heartbeat_interval_s,
                      b.consent_version,
                      b.consent_categories,
                      b.declared_metric_ids,
                      b.declared_eval_ids};
}
bool composed_fallback(std::optional<FallbackReason> reason) {
  return reason == FallbackReason::StaticComposedRefused ||
         reason == FallbackReason::ComposedExactGuardFailed;
}
bool optimized(std::optional<ExecutedStrategy> strategy) {
  return strategy == ExecutedStrategy::RescoreFusion ||
         strategy == ExecutedStrategy::ComposedExact;
}
bool valid_interval(const ProcessInterval& i, std::uint64_t utc,
                    std::uint64_t mono) {
  if (i.start_utc_ns == 0 || i.start_utc_ns > utc || i.start_mono_ns > mono)
    return false;
  if (!i.end_utc_ns && !i.end_mono_ns) return true;
  return i.end_utc_ns && i.end_mono_ns && *i.end_utc_ns >= i.start_utc_ns &&
         *i.end_utc_ns <= utc && *i.end_mono_ns >= i.start_mono_ns &&
         *i.end_mono_ns <= mono;
}
std::expected<void, Rejection> upload_metrics(const std::vector<Metric>& values,
                                              const Registration& r) {
  for (const auto& m : values)
    if (!m.id.is_builtin() && !contains(r.declared_metric_ids, m.id))
      return std::unexpected(Rejection::UndeclaredMetric);
  return {};
}
}  // namespace
ConsentCategory category(Kind value) noexcept {
  switch (value) {
    case Kind::RunStarted:
    case Kind::EmitterStarted:
    case Kind::RunEnded:
    case Kind::Failure:
    case Kind::OutboxDrops:
      return ConsentCategory::Lifecycle;
    case Kind::Heartbeat:
    case Kind::Progress:
      return ConsentCategory::Progress;
    case Kind::Metrics:
      return ConsentCategory::Metrics;
    case Kind::Eval:
      return ConsentCategory::Evals;
    case Kind::GpuVisibility:
    case Kind::GpuBinding:
    case Kind::ProcessInterval:
      return ConsentCategory::Accounting;
  }
  // Invalid C++ enum casts are outside Rust's inhabited value domain. This
  // sentinel has no valid label and therefore cannot pass a wire encoder.
  return static_cast<ConsentCategory>(255);
}
Kind kind(const EventBody& b) noexcept { return static_cast<Kind>(b.index()); }
std::expected<MetricId, Error> MetricId::parse(std::string_view value) {
  if (value.empty() || value.size() > 64 || value[0] < 'a' || value[0] > 'z' ||
      !std::ranges::all_of(value, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
               c == '_';
      }))
    return invalid;
  return MetricId(std::string(value));
}
bool MetricId::is_builtin() const noexcept {
  constexpr std::array ids{
      "loss",         "grad_norm",  "learning_rate",
      "reward_mean",  "reward_std", "kl",
      "entropy",      "clip_ratio", "completion_length_mean",
      "advantage_std"};
  return std::ranges::find(ids, value_) != ids.end();
}
std::expected<GpuKey, Error> GpuKey::parse(std::string_view value) {
  if (!hex(value, 32)) return invalid;
  return GpuKey(std::string(value));
}
std::expected<NonZeroCount, Error> NonZeroCount::create(std::uint64_t v) {
  if (v == 0) return invalid;
  return NonZeroCount(v);
}
std::expected<Consent, Error> Consent::parse(std::string_view b) {
  auto v = detail::decode<Consent>(b, max_consent_bytes, true);
  if (!v || !v->validate()) return invalid;
  return v;
}
std::expected<void, Error> Consent::validate() const {
  if (!detail::enums_valid(*this) || !unique(categories)) return invalid;
  return {};
}
bool Consent::allows(ConsentCategory c) const {
  return contains(categories, c);
}
bool Consent::allows_kind(Kind k) const { return allows(category(k)); }
std::expected<Registration, Error> Registration::parse(std::string_view b) {
  auto v = detail::decode<Registration>(b, max_registration_bytes, true);
  if (!v || !v->validate()) return invalid;
  return v;
}
std::expected<void, Error> Registration::validate_metadata() const {
  if (!detail::enums_valid(*this) || role != Role::Coordinator ||
      world_size == 0 || world_size > max_world_size ||
      heartbeat_interval_s < min_heartbeat_seconds ||
      heartbeat_interval_s > max_heartbeat_seconds ||
      !((sdk_version == SdkVersion::V070 && runtime_version == Runtime::V070) ||
        (sdk_version == SdkVersion::V080 &&
         runtime_version == Runtime::V080)) ||
      (adapter_version && *adapter_version != sdk_version) ||
      ((framework == ObservedFramework::SkyrlGrpo ||
        framework == ObservedFramework::MilesGrpo ||
        framework == ObservedFramework::SlimeGrpo) &&
       (sdk_version != SdkVersion::V080 || mode != Mode::Profile ||
        strategy.has_value())) ||
      (runtime_version == Runtime::V080 &&
       fallback_reason == FallbackReason::StaticFusionRefused) ||
      (runtime_version != Runtime::V080 &&
       composed_fallback(fallback_reason)) ||
      horizon_steps == 0 || !unique(consent_categories) ||
      declared_metric_ids.size() > max_metrics ||
      declared_eval_ids.size() > max_metrics || !unique(declared_metric_ids) ||
      !unique(declared_eval_ids) || (strategy && !strategy->validate()) ||
      (mode == Mode::Optimize && !strategy) ||
      (authorization_id && mode != Mode::Optimize) ||
      (fallback_reason.has_value() != (mode == Mode::BaselineFallback)) ||
      ((framework == ObservedFramework::Unknown) !=
       (coverage == Coverage::EntrypointOnly)) ||
      ((coverage == Coverage::EntrypointOnly) != !adapter_version))
    return invalid;
  return {};
}
std::expected<void, Error> Registration::validate() const {
  if (!validate_metadata() || consent_categories.empty() ||
      (!allows(ConsentCategory::Metrics) && !allows(ConsentCategory::Evals) &&
       !declared_metric_ids.empty()) ||
      (!allows(ConsentCategory::Evals) && !declared_eval_ids.empty()))
    return invalid;
  return {};
}
bool Registration::allows(ConsentCategory c) const {
  return contains(consent_categories, c);
}
bool Registration::allows_planning() const {
  return validate().has_value() && mode == Mode::Optimize &&
         framework == ObservedFramework::TrlGrpo &&
         allows(ConsentCategory::Planning);
}
std::expected<std::string, Error> Registration::canonical_bytes() const {
  if (!validate()) return invalid;
  return detail::encode(*this, max_registration_bytes);
}
RunStarted Registration::start_metadata() const {
  return RunStarted{mode,
                    framework,
                    coverage,
                    sdk_version,
                    adapter_version,
                    runtime_version,
                    strategy,
                    authorization_id,
                    fallback_reason,
                    horizon_steps,
                    role,
                    world_size,
                    heartbeat_interval_s,
                    consent_version,
                    consent_categories,
                    declared_metric_ids,
                    declared_eval_ids};
}
std::expected<OutboxHealth, Error> OutboxHealth::parse(std::string_view b) {
  auto v = detail::decode<OutboxHealth>(b, max_outbox_health_bytes, true);
  if (!v || !v->canonical_bytes()) return invalid;
  return v;
}
std::expected<std::string, Error> OutboxHealth::canonical_bytes() const {
  return detail::encode(*this, max_outbox_health_bytes);
}
std::expected<OutboxHealth, Error> OutboxHealth::merge(
    const OutboxHealth& other) const {
  if (emitter_id != other.emitter_id || schema != other.schema) return invalid;
  auto result = *this;
  if (other.writer == OutboxWriter::Closed)
    result.writer = OutboxWriter::Closed;
  result.published_through_seq =
      std::max(result.published_through_seq, other.published_through_seq);
  result.append_failed = std::max(result.append_failed, other.append_failed);
  result.durability_uncertain =
      std::max(result.durability_uncertain, other.durability_uncertain);
  result.health_write_failures =
      std::max(result.health_write_failures, other.health_write_failures);
  for (const auto& [k, v] : other.dropped) {
    auto it = result.dropped.find(k);
    if (it == result.dropped.end())
      result.dropped.emplace(k, v);
    else
      it->second = std::max(it->second, v);
  }
  return result;
}
std::expected<void, Error> RunEvent::validate_local() const {
  if (label(schema).empty() || label(consent_version).empty() ||
      !detail::enums_valid(body) || utc_ns == 0 || utc_ns > max_utc_ns)
    return invalid;
  return validate_payload();
}
std::expected<void, Error> RunEvent::validate_payload() const {
  if (seq == 0 || !detail::enums_valid(body)) return invalid;
  const bool valid = std::visit(
      [&](const auto& b) {
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::same_as<B, RunStarted>)
          return registration_from(b, emitter_id)
                     .validate_metadata()
                     .has_value() &&
                 b.consent_version == consent_version;
        else if constexpr (std::same_as<B, EmitterStarted>) {
          switch (b.role) {
            case Role::Coordinator:
              return !b.rank || *b.rank == 0;
            case Role::Rank:
              return b.rank && *b.rank < max_world_size;
            case Role::Worker:
              return !b.rank || *b.rank < max_world_size;
          }
          return false;
        } else if constexpr (std::same_as<B, Progress>)
          return b.from_step <= b.to_step && b.to_step <= b.completed_steps;
        else if constexpr (std::same_as<B, Metrics> || std::same_as<B, Eval>)
          return valid_metrics(b.values);
        else if constexpr (std::same_as<B, GpuVisibility>) {
          if (b.models.size() > max_bound_gpus ||
              !unique_by(b.models, [](const auto& g) { return g.model; }))
            return false;
          std::uint32_t count = 0;
          for (const auto& g : b.models) {
            if (g.model == CudaModel::NotApplicable || g.count == 0 ||
                g.count > max_world_size || g.count > max_world_size - count)
              return false;
            count += g.count;
          }
          return true;
        } else if constexpr (std::same_as<B, GpuBinding>)
          return b.gpus.size() <= max_bound_gpus &&
                 std::ranges::all_of(
                     b.gpus,
                     [](const auto& g) {
                       return g.model != CudaModel::NotApplicable &&
                              g.memory_gib >= 1 && g.memory_gib <= 1024;
                     }) &&
                 unique_by(b.gpus, [](const auto& g) -> const auto& {
                   return g.gpu_key;
                 });
        else if constexpr (std::same_as<B, ProcessInterval>)
          return valid_interval(b, utc_ns, mono_ns);
        else if constexpr (std::same_as<B, RunEnded>)
          return (!b.record_sha256 || hex(*b.record_sha256, 64)) &&
                 (!b.fallback_reason ||
                  b.executed_strategy == ExecutedStrategy::Baseline) &&
                 (b.status != TerminalStatus::Refused ||
                  (b.completed_steps == 0 && !b.executed_strategy));
        else if constexpr (std::same_as<B, OutboxDrops>)
          return !b.counts.empty() &&
                 std::ranges::all_of(
                     b.counts, [](const auto& p) { return p.second > 0; });
        else
          return true;
      },
      body);
  if (!valid) return invalid;
  return {};
}
std::expected<RunEvent, Error> RunEvent::parse(std::string_view b) {
  auto v = detail::decode_event(b);
  if (!v || !v->canonical_bytes()) return invalid;
  return v;
}
std::expected<std::string, Error> RunEvent::canonical_bytes() const {
  if (!validate_local()) return invalid;
  return detail::encode(*this, max_record_bytes);
}
std::expected<Registration, Error> RunEvent::registration() const {
  const auto* b = std::get_if<RunStarted>(&body);
  if (!b || !canonical_bytes()) return invalid;
  auto r = registration_from(*b, emitter_id);
  if (!r.allows(ConsentCategory::Lifecycle) || !r.canonical_bytes())
    return invalid;
  return r;
}
std::expected<void, Rejection> RunEvent::validate_for_upload(
    const UuidV4& expected_run, const Registration& r) const {
  if (utc_ns == 0 || utc_ns > max_utc_ns)
    return std::unexpected(Rejection::TimestampRange);
  if (!canonical_bytes() || !r.validate())
    return std::unexpected(Rejection::InvalidArtifact);
  if (run_id != expected_run) return std::unexpected(Rejection::RunIdMismatch);
  const bool coordinator = emitter_id == r.emitter_id;
  const auto k = kind(body);
  if ((k == Kind::RunStarted || k == Kind::RunEnded) && !coordinator)
    return std::unexpected(Rejection::CoordinatorMismatch);
  if (consent_version != r.consent_version || !r.allows(category(k)))
    return std::unexpected(Rejection::ConsentRequired);
  return std::visit(
      [&](const auto& b) -> std::expected<void, Rejection> {
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::same_as<B, RunEnded>) {
          if ((r.runtime_version == Runtime::V070 &&
               b.executed_strategy == ExecutedStrategy::ComposedExact) ||
              (r.runtime_version == Runtime::V080 &&
               b.executed_strategy == ExecutedStrategy::RescoreFusion) ||
              (r.runtime_version != Runtime::V080 &&
               composed_fallback(b.fallback_reason)))
            return std::unexpected(Rejection::StrategyMismatch);
          if (r.coverage == Coverage::EntrypointOnly &&
              optimized(b.executed_strategy))
            return std::unexpected(Rejection::EntrypointOnly);
          if (optimized(b.executed_strategy) &&
              (r.framework != ObservedFramework::TrlGrpo ||
               r.mode != Mode::Optimize))
            return std::unexpected(Rejection::StrategyMismatch);
        } else if constexpr (std::same_as<B, GpuBinding>) {
          if (r.coverage == Coverage::EntrypointOnly && !b.gpus.empty())
            return std::unexpected(Rejection::EntrypointOnly);
        } else if constexpr (std::same_as<B, RunStarted>) {
          if (registration_from(b, emitter_id) != r)
            return std::unexpected(Rejection::RegistrationMismatch);
        } else if constexpr (std::same_as<B, EmitterStarted>) {
          if ((b.role == Role::Coordinator) != coordinator)
            return std::unexpected(Rejection::CoordinatorMismatch);
          if (b.rank && *b.rank >= r.world_size)
            return std::unexpected(Rejection::RankOutOfRange);
        } else if constexpr (std::same_as<B, Eval>) {
          if (!contains(r.declared_eval_ids, b.eval_id))
            return std::unexpected(Rejection::UndeclaredEval);
          return upload_metrics(b.values, r);
        } else if constexpr (std::same_as<B, Metrics>)
          return upload_metrics(b.values, r);
        else if constexpr (std::same_as<B, OutboxDrops>) {
          for (const auto& [key, count] : b.counts) {
            (void)count;
            if (!r.allows(category(key)))
              return std::unexpected(Rejection::ConsentRequired);
          }
        }
        return {};
      },
      body);
}
ReplayKey RunEvent::replay_key() const {
  return ReplayKey{run_id, emitter_id, seq};
}
std::expected<std::string, Error> RunEvent::digest() const {
  auto b = canonical_bytes();
  if (!b) return invalid;
  auto hash = crypto::sha256(
      std::span(reinterpret_cast<const std::uint8_t*>(b->data()), b->size()));
  if (!hash) return invalid;
  auto text = crypto::lower_hex(*hash);
  if (!text) return invalid;
  return *text;
}
std::expected<Replay, Error> RunEvent::replay_against(
    std::optional<std::string_view> stored) const {
  auto d = digest();
  if (!d) return invalid;
  if (!stored) return Replay::New;
  return *stored == *d ? Replay::Duplicate : Replay::Conflict;
}
std::optional<std::uint64_t> RunEvent::completed_steps() const {
  return std::visit(
      [](const auto& b) -> std::optional<std::uint64_t> {
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::same_as<B, Heartbeat> || std::same_as<B, Progress> ||
                      std::same_as<B, RunEnded>)
          return b.completed_steps;
        else if constexpr (std::same_as<B, Failure>)
          return b.last_completed_step;
        else
          return {};
      },
      body);
}
std::expected<void, Rejection> RunEvent::validate_first() const {
  if (seq != 1) return std::unexpected(Rejection::MonotonicOrder);
  return {};
}
std::expected<void, Rejection> RunEvent::validate_follows(
    const RunEvent& p) const {
  auto later = completed_steps(), earlier = p.completed_steps();
  if (run_id != p.run_id || emitter_id != p.emitter_id || seq <= p.seq ||
      mono_ns < p.mono_ns || (later && earlier && *later < *earlier))
    return std::unexpected(Rejection::MonotonicOrder);
  return {};
}
std::expected<ClockStatus, Rejection> RunEvent::clock_at_receipt(
    std::uint64_t receipt) const {
  const auto oldest =
      receipt > max_event_age_ns ? receipt - max_event_age_ns : 0;
  if (utc_ns == 0 || utc_ns > max_utc_ns || receipt == 0 ||
      receipt > max_utc_ns || utc_ns < oldest)
    return std::unexpected(Rejection::TimestampRange);
  if (const auto* i = std::get_if<ProcessInterval>(&body);
      i && i->start_utc_ns < oldest)
    return std::unexpected(Rejection::TimestampRange);
  return utc_ns > receipt + max_client_clock_lead_ns
             ? ClockStatus::Suspect
             : ClockStatus::WithinWindow;
}
std::expected<EventBatch, Error> EventBatch::parse(std::string_view b) {
  auto doc = detail::Document::parse(b, max_batch_bytes);
  if (!doc) return invalid;
  const auto& root = doc->nodes[0];
  if (root.shape != detail::Shape::Object || root.children.size() != 2)
    return invalid;
  std::optional<std::size_t> schema_node, records_node;
  for (std::size_t i = 0; i < 2; ++i) {
    if (root.keys[i] == "schema") {
      if (schema_node) return invalid;
      schema_node = root.children[i];
    } else if (root.keys[i] == "records") {
      if (records_node) return invalid;
      records_node = root.children[i];
    } else
      return invalid;
  }
  if (!schema_node || !records_node) return invalid;
  auto schema = detail::read<BatchSchema>(*doc, *schema_node, true);
  const auto& records = doc->nodes[*records_node];
  if (!schema || records.shape != detail::Shape::Array ||
      records.children.empty() || records.children.size() > max_batch_records)
    return invalid;
  EventBatch result{*schema, {}};
  result.records.reserve(records.children.size());
  for (auto index : records.children) {
    auto e = detail::decode_event(doc->raw(index));
    if (!e || !e->validate_payload() || !detail::encode(*e, max_record_bytes))
      return invalid;
    result.records.push_back(std::move(*e));
  }
  if (!detail::encode(result, max_batch_bytes)) return invalid;
  return result;
}
std::expected<std::string, Error> EventBatch::canonical_bytes() const {
  if (records.empty() || records.size() > max_batch_records) return invalid;
  for (const auto& r : records)
    if (!r.canonical_bytes()) return invalid;
  return detail::encode(*this, max_batch_bytes);
}
}  // namespace akavion::protocol::telemetry
