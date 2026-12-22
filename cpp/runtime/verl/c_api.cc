#include "c_api.h"

#include <cstring>

#include "admission.h"

extern "C" int akavion_verl_admit_v1(const char* input, size_t input_length,
                                     char* output, size_t output_capacity,
                                     size_t* output_length) noexcept {
  if (output_length == nullptr) return 1;
  *output_length = 0;
  if (input == nullptr || output == nullptr || output_capacity == 0 ||
      input_length > akavion::verl::kMaxFactsBytes) {
    return 1;
  }
  output[0] = '\0';
  try {
    const auto decision = akavion::verl::admit({input, input_length});
    const auto text = akavion::verl::decision_json(decision);
    *output_length = text.size();
    if (text.size() >= output_capacity) return 2;
    std::memcpy(output, text.c_str(), text.size() + 1);
    return 0;
  } catch (...) {
    // No allocator/parser/exception diagnostics or raw input cross the ABI.
    return 3;
  }
}
