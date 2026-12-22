#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "akavion/protocol/assessment_response.h"
namespace akavion::protocol::assessment_response_test {
inline void require(bool b) {
  if (!b) throw std::runtime_error("assessment response assertion failed");
}
inline std::string load(const std::string& name) {
  std::ifstream f(name, std::ios::binary);
  require(f.good());
  return {std::istreambuf_iterator<char>(f), {}};
}
struct Fixture {
  std::string request, response;
};
inline Fixture golden(std::string_view root) {
  const auto path = std::string(root) + "/cpp/tests/fixtures/planning-service/";
  return {load(path + "assessment-request.synthetic.v1.json"),
          load(path + "assessment-response.synthetic.v1.json")};
}
}  // namespace akavion::protocol::assessment_response_test
