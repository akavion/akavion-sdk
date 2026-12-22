#include "../../protocol/src/assessment_response_json.h"
#include "../../protocol/src/execution_profile_link_local.h"
#include "akavion/protocol/telemetry.h"
#include "runtime_control_json.h"

namespace akavion::runtime::detail {
namespace observed = protocol::execution::profile_link_detail;
bool json_syntax(std::string_view raw) {
  return bounded(raw) && protocol::assessment_response_detail::content(raw);
}
bool json_value(std::string_view raw) {
  return observed::parse_local(raw).has_value();
}
std::string value_schema(std::string_view raw) {
  const auto value = observed::parse_local(raw);
  return value && value->schema ? *value->schema : std::string{};
}
bool finite_number(std::string_view raw, double& out) {
  const auto value = protocol::telemetry::FiniteMetric::parse(raw);
  if (!value) return false;
  const auto number = value->as_f64();
  if (!number) return false;
  out = *number;
  return true;
}
Result<std::string> resolved_value(std::string_view raw) {
  if (!json_value(raw)) return fail("native_facts_invalid");
  std::string current(raw);
  for (;;) {
    const auto bytes = trim(current);
    if (bytes.empty() || bytes.front() != '{') return current;
    std::vector<std::pair<std::string, glz::raw_json>> fields;
    if (glz::read<strict>(fields, bytes)) return fail("native_facts_invalid");
    if (fields.empty() ||
        fields.front().first != "$serde_json::private::RawValue")
      return current;
    if (fields.size() != 1) return fail("native_facts_invalid");
    std::string decoded;
    if (!scalar(fields.front().second.str, decoded))
      return fail("native_facts_invalid");
    current = std::move(decoded);
  }
}
Result<Object> value_object(std::string_view raw) {
  const auto resolved = resolved_value(raw);
  if (!resolved) return std::unexpected(resolved.error());
  return object(*resolved, true);
}
}  // namespace akavion::runtime::detail
