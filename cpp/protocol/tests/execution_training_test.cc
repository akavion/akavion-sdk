#include "akavion/protocol/execution_training.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <type_traits>

#include "../src/execution_training_json.h"
#include "akavion/protocol/execution_records.h"
#include "execution_training_driver.h"
namespace p = akavion::protocol;
namespace e = p::execution;
namespace {
void require(bool value) {
  if (!value) throw std::runtime_error("m2g4_training_unit_failure");
}
std::string read(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("m2g4_fixture_unavailable");
  return {std::istreambuf_iterator<char>{file},
          std::istreambuf_iterator<char>{}};
}
}  // namespace
static_assert(std::is_copy_constructible_v<e::TrainingRecord>);
static_assert(std::is_copy_assignable_v<e::TrainingRecord>);
static_assert(std::is_nothrow_move_constructible_v<e::TrainingRecord>);
static_assert(std::is_nothrow_move_assignable_v<e::TrainingRecord>);
static_assert(std::is_trivially_copyable_v<e::TrainingStatus>);
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    // Both public versions must coexist in one TU and one executable. Their
    // decoders used to share a C++ name and mangled symbol despite differing
    // return types, which isolated version tests could not detect.
    const auto current_input = read(
        std::string(argv[1]) + "/../m2g2/training-local.synthetic.v3.json");
    const auto current = e::decode_training_record(current_input);
    require(current.has_value());
    const auto current_bytes = e::serialize_value(*current);
    require(current_bytes.has_value());
    require(e::decode_training_record(*current_bytes) == current);
    require(!e::decode_training_record_v2(current_input));
    for (const std::string_view name :
         {"synthetic/historical-refusal.from-R-review-test.json",
          "synthetic/historical-permissive.json"}) {
      auto input = read(std::string(argv[1]) + "/" + std::string(name));
      require(!e::decode_training_record(input));
      auto value = e::decode_training_record_v2(input);
      require(value.has_value());
      input.assign("destroy source buffer");
      auto copy = *value;
      auto moved = std::move(copy);
      copy = *value;
      moved = std::move(copy);
      require(moved == *value);
      const auto out = e::serialize_value(moved);
      require(out.has_value());
      auto again = e::decode_training_record_v2(*out);
      require(again && *again == moved);
      copy = *value;
      copy.native.abi += "changed";
      require(copy != *value);  // nested equality contributes, no aliasing
    }
    e::TrainingRecord empty;
    const auto canonical = e::serialize_value(empty);
    require(canonical.has_value());
    const auto token = canonical->find("\"reason\":null,");
    require(token != std::string::npos);
    auto omitted = *canonical;
    omitted.erase(token, std::string_view{"\"reason\":null,"}.size());
    auto missing = e::decode_training_record_v2(omitted);
    require(missing && !missing->reason);
    require(e::serialize_value(*missing) == canonical);
    require(!e::decode_training_record_v2(*canonical + "{}"));
    for (const std::string_view bad :
         {R"("x\ud800y")", R"("x\udc00y")", R"("x\ud800\u0041y")",
          R"("x\ud800\ud800y")"}) {
      auto input = *canonical;
      input.replace(token, std::string_view{"\"reason\":null"}.size(),
                    "\"reason\":" + std::string(bad));
      require(!e::decode_training_record_v2(input));
    }
    for (auto member :
         {&e::TrainingRecord::schema, &e::TrainingRecord::runtime_version,
          &e::TrainingRecord::transitive_imports}) {
      auto bad = empty;
      bad.*member = std::string(1, static_cast<char>(0xff));
      require(!e::serialize_value(bad));
    }
    {
      auto bad = empty;
      bad.reason = std::string(1, static_cast<char>(0xff));
      require(!e::serialize_value(bad));
    }
    for (auto member :
         {&e::NativeBinding::artifact_sha256, &e::NativeBinding::build_identity,
          &e::NativeBinding::abi}) {
      auto bad = empty;
      bad.native.*member = std::string(1, static_cast<char>(0xff));
      require(!e::serialize_value(bad));
    }
    for (const auto status : p::m2g4::detail::statuses) {
      auto text = e::serialize_value(status);
      require(text && e::decode_training_status(*text) == status);
    }
    // Intentionally forge a fixed-underlying enum to test writer refusal.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    require(!e::serialize_value(static_cast<e::TrainingStatus>(255)));
    {
      auto bad = empty;
      // Intentionally forge a fixed-underlying enum to test writer refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      bad.strategy = static_cast<p::assessment::run::Strategy>(255);
      require(!e::serialize_value(bad));
    }
    {
      auto bad = empty;
      // Intentionally forge a fixed-underlying enum to test writer refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      bad.source = static_cast<p::run::Source>(255);
      require(!e::serialize_value(bad));
    }
    auto large = *canonical;
    large.append(e::max_dto_bytes - large.size(), ' ');
    require(e::decode_training_record_v2(large).has_value());
    large += ' ';
    require(!e::decode_training_record_v2(large));
    require(!e::decode_training_status(R"({"complete":null})"));
    require(!e::decode_training_record_v2("[]"));
    // Native-only invalid values have no safe Rust equivalent. No fake oracle.
    require(p::m2g4_test::reply("status_dto\tFF") == "helper_invalid");
    std::cout << "m2g4_training_unit_ok\n";
  } catch (...) {
    std::cerr << "m2g4_training_unit_failure\n";
    return 2;
  }
}
