// Isolated sibling codec: shared execution_json.h remains byte-for-byte stable.
#pragma once
#include "akavion/protocol/execution_training.h"
#include "execution_json.h"
namespace akavion::protocol::m2g4::detail {
namespace e = execution;
namespace base = e::detail;
namespace leaf = base::leaf;
template <typename T, typename M, bool MissingNone>
struct Field {
  static_assert(!MissingNone || leaf::Optional<M>::value,
                "Only optional members may default to None on missing input");
  std::string_view key;
  M T::* member;
  static constexpr bool missing_none = MissingNone;
};
template <bool MissingNone = false, typename T, typename M>
consteval auto field(std::string_view key, M T::* member) {
  return Field<T, M, MissingNone>{key, member};
}
using T = e::TrainingRecord;
inline constexpr auto fields = std::tuple{
    field("schema", &T::schema),
    field("runtime_version", &T::runtime_version),
    field("status", &T::status),
    field<true>("reason", &T::reason),
    field("last_completed_optimizer_step", &T::last_completed_optimizer_step),
    field("partial_state", &T::partial_state),
    field("strategy", &T::strategy),
    field("source", &T::source),
    field("native", &T::native),
    field("native_event_count", &T::native_event_count),
    field("monitor_overhead_ns", &T::monitor_overhead_ns),
    field("startup_us", &T::startup_us),
    field("fallback_batches", &T::fallback_batches),
    field("event_log_dropped_events", &T::event_log_dropped_events),
    field("event_log_dropped_bytes", &T::event_log_dropped_bytes),
    field("all_in_host_wall_us", &T::all_in_host_wall_us),
    field("transitive_imports", &T::transitive_imports),
    field("resumable", &T::resumable)};
inline constexpr std::array statuses{
    e::TrainingStatus::Complete, e::TrainingStatus::StaticFusionRefused,
    e::TrainingStatus::RefusedBeforeUpdate, e::TrainingStatus::FailedPartial};
template <typename V>
bool read(V& value, std::string_view bytes) {
  if constexpr (std::same_as<V, e::TrainingStatus>) {
    std::string text;
    if (glz::read<leaf::strict>(text, bytes)) return false;
    for (const auto candidate : statuses) {
      if (text == e::label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::same_as<V, run::Source>) {
    return m2f1::detail::read_value(value, bytes);
  } else {
    // NativeBinding uses the reviewed object reader. Strategy and Source use
    // their existing vocabulary codec (try_from String), never plain enum maps.
    return base::read_value(value, bytes, false);
  }
}
inline bool read_record(T& value, std::string_view bytes) {
  bytes = leaf::trim(bytes);
  if (bytes.empty() || bytes.front() != '{') return false;
  constexpr auto count = std::tuple_size_v<decltype(fields)>;
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> pairs;
  if (glz::read<leaf::strict>(pairs, bytes)) return false;
  std::array<bool, count> seen{};
  for (const auto& [key, raw] : pairs) {
    bool found = false, okay = true;
    std::size_t index = 0;
    std::apply(
        [&](const auto&... f) {
          (
              [&] {
                if (key == f.key) {
                  found = true;
                  if (seen[index])
                    okay = false;
                  else {
                    seen[index] = true;
                    okay = read(value.*(f.member), raw.str);
                  }
                }
                ++index;
              }(),
              ...);
        },
        fields);
    if (!found || !okay) return false;
  }
  bool complete = true;
  std::size_t index = 0;
  std::apply(
      [&](const auto&... f) {
        ((complete = complete && (seen[index++] || f.missing_none)), ...);
      },
      fields);
  return complete;
}
template <typename V>
std::expected<V, Error> decode(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > e::max_dto_bytes) return leaf::invalid;
  glz::skip skipped{};
  if (glz::read<leaf::strict>(skipped, bytes)) return leaf::invalid;
  V value{};
  if constexpr (std::same_as<V, T>) {
    if (!read_record(value, bytes)) return leaf::invalid;
  } else if (!read(value, bytes))
    return leaf::invalid;
  return value;
}
template <typename V>
bool write(std::string& out, const V& value) {
  if constexpr (std::same_as<V, e::TrainingStatus>) {
    const auto text = e::label(value);
    return !text.empty() && leaf::write_string(out, text);
  } else
    return base::write_value(out, value);
}
template <typename V>
std::expected<std::string, Error> serialize(const V& value) {
  std::string out;
  if constexpr (std::same_as<V, T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... f) {
          (
              [&] {
                if (!first) out += ',';
                first = false;
                okay = leaf::write_string(out, f.key) && okay;
                out += ':';
                // Missing default is deliberately not a writer-omission flag.
                okay = write(out, value.*(f.member)) && okay;
              }(),
              ...);
        },
        fields);
    out += '}';
    if (!okay) return leaf::invalid;
  } else if (!write(out, value))
    return leaf::invalid;
  glz::skip skipped{};
  if (glz::read<leaf::strict>(skipped, out)) return leaf::invalid;
  return out;
}
}  // namespace akavion::protocol::m2g4::detail
