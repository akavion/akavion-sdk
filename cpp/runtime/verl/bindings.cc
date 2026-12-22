#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <array>
#include <limits>
#include <string>
#include <vector>

#include "admission.h"
#include "c_api.h"
#include "hooks.h"
#include "packing.h"

namespace nb = nanobind;
namespace {
std::string invalid_facts() {
  akavion::verl::Decision failure;
  failure.add(akavion::verl::Reason::InvalidFacts);
  return akavion::verl::decision_json(failure);
}
}  // namespace
NB_MODULE(_akavion_verl_cpp, module) {
  akavion::verl::register_hooks(module);
  module.doc() =
      "Experimental C++23 veRL configuration admission; no wheel/ABI or GPU "
      "acceptance.";
  module.def("packing_plan", [](nb::handle flags, nb::handle micro,
                                nb::handle warmup) {
    if (!PyList_CheckExact(flags.ptr()) || nb::len(flags) > 65536 ||
        !PyLong_CheckExact(micro.ptr()) || !PyBool_Check(warmup.ptr()))
      throw nb::value_error("verl_packing_geometry");
    const auto size = PyLong_AsUnsignedLongLong(micro.ptr());
    if (PyErr_Occurred() || size > 65536) {
      PyErr_Clear();
      throw nb::value_error("verl_packing_geometry");
    }
    std::vector<std::uint8_t> zero;
    zero.reserve(nb::len(flags));
    for (auto flag : nb::borrow<nb::list>(flags)) {
      if (!PyBool_Check(flag.ptr()))
        throw nb::value_error("verl_packing_geometry");
      zero.push_back(flag.is(nb::bool_(true)) ? 1 : 0);
    }
    auto plan = akavion::verl::packing_plan(
        zero, static_cast<std::size_t>(size), warmup.is(nb::bool_(true)));
    if (!plan) throw nb::value_error("verl_packing_geometry");
    auto encode = [](const auto& batches) {
      nb::list result;
      for (const auto& batch : batches) {
        nb::list rows;
        for (auto row : batch) rows.append(row);
        result.append(rows);
      }
      return result;
    };
    nb::dict result;
    result["packed"] = plan->packed;
    result["gradient"] = encode(plan->gradient);
    result["witness"] = encode(plan->witness);
    return result;
  });
  module.def(
      "verl_admit",
      [](nb::handle facts) -> std::string {
        // Inspect immutable Unicode before converting; the std::string caster
        // would copy an unbounded client input before our byte limit could
        // reject it. GIL stays held, facts remains live, and no pointer escapes
        // this call.
        if (!PyUnicode_CheckExact(facts.ptr()))
          throw nb::type_error("verl_facts_must_be_string");
        const auto characters = PyUnicode_GetLength(facts.ptr());
        if (characters < 0) {
          PyErr_Clear();
          return invalid_facts();
        }
        if (static_cast<std::size_t>(characters) >
            akavion::verl::kMaxFactsBytes)
          return invalid_facts();
        Py_ssize_t length{};
        // At most 4 UTF-8 bytes per already-bounded code point; reject byte
        // limit before allocating parser-owned strings. Invalid surrogates are
        // sanitized.
        const auto* input = PyUnicode_AsUTF8AndSize(facts.ptr(), &length);
        if (input == nullptr || length < 0) {
          PyErr_Clear();
          return invalid_facts();
        }
        if (static_cast<std::size_t>(length) > akavion::verl::kMaxFactsBytes)
          return invalid_facts();
        std::array<char, akavion::verl::kMaxDecisionBytes> output{};
        std::size_t output_length{};
        const auto result =
            akavion_verl_admit_v1(input, static_cast<std::size_t>(length),
                                  output.data(), output.size(), &output_length);
        if (result == 0) return {output.data(), output_length};
        akavion::verl::Decision failure;
        failure.add(akavion::verl::Reason::NativeFailure);
        return akavion::verl::decision_json(failure);
      },
      nb::arg("facts_json"));
  module.def("source_pins", [] {
    nb::dict pins;
    for (const auto& pin : akavion::verl::source_pins()) {
      pins[nb::str(pin.path.data(), pin.path.size())] =
          nb::str(pin.git_blob_sha1.data(), pin.git_blob_sha1.size());
    }
    return pins;
  });
}
