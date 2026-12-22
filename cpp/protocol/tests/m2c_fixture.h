#pragma once
#include <string_view>
namespace m2c_test {
inline constexpr std::string_view request = R"fixture({
  "schema": "akavion.plan-request.v1",
  "request_id": "0123456789abcdef0123456789abcdef",
  "created_at": 1800000000,
  "profile": "synthetic_fixture_v1",
  "capabilities": {
    "framework": "trl_grpo",
    "dense_model": true,
    "single_process": true,
    "vllm": false,
    "gpu_count": 1,
    "memory_gib_per_gpu": 1
  },
  "permitted_bundles": ["baseline"]
}
)fixture";
}  // namespace m2c_test
