// SOURCE-ONLY fixed unit draft. Standard allocation; fault injection is
// isolated.
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "../src/execution_readers_json.h"
#include "execution_readers_driver.h"
namespace p = akavion::protocol;
namespace e = p::execution;
namespace t = p::m2g3_test;
void require(bool value) {
  if (!value) throw std::runtime_error("m2g3_reader_test_failure");
}
std::string read(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("m2g3_fixture_unavailable");
  return {std::istreambuf_iterator<char>{stream},
          std::istreambuf_iterator<char>{}};
}
// Native-only literal safety seams, separate from Rust parity comparisons.
// Recurse the private record metadata only to select each leaf; success/refusal
// is observed through the actual public record writer, not through a mock.
template <typename T, typename Callback>
void leaves(T& value, Callback callback) {
  if constexpr (requires { e::detail::Record<T>::fields; }) {
    std::apply(
        [&](const auto&... field) {
          (leaves(value.*(field.member), callback), ...);
        },
        e::detail::Record<T>::fields);
  } else if constexpr (e::detail::leaf::Optional<T>::value) {
    if (!value) value.emplace();
    leaves(*value, callback);
  } else
    callback(value);
}
template <typename T>
void require_writer_refusal(const T& value) {
  require(!e::serialize_value(value));
  if constexpr (std::constructible_from<e::LocalTrainingManifest, T>)
    require(!e::serialize_value(e::LocalTrainingManifest{value}));
}
template <typename T>
void literal_safety(T value) {
  leaves(value, [&](auto& member) {
    using M = std::remove_cvref_t<decltype(member)>;
    if constexpr (std::is_enum_v<M>) {
      const auto original = member;
      // Intentional native-only forgery, unrepresentable in Rust; writer must
      // refuse. NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      member = static_cast<M>(255);
      require_writer_refusal(value);
      member = original;
    } else if constexpr (std::same_as<M, std::string>) {
      auto original = member;
      for (const std::string& invalid :
           {std::string(1, static_cast<char>(0xff)),
            std::string{static_cast<char>(0xc0), static_cast<char>(0xaf)},
            std::string(1, static_cast<char>(0x80))}) {
        member = invalid;
        require_writer_refusal(value);
      }
      member = original;
    }
  });
}
static_assert(!std::is_default_constructible_v<e::LocalTrainingManifest>);
static_assert(std::is_copy_constructible_v<e::LocalTrainingManifest>);
static_assert(std::is_copy_assignable_v<e::LocalTrainingManifest>);
static_assert(std::is_nothrow_move_constructible_v<e::LocalTrainingManifest>);
static_assert(std::is_nothrow_move_assignable_v<e::LocalTrainingManifest>);
template <typename T>
void dto_ownership(const T& value) {
  literal_safety(value);
  const auto expected = e::serialize_value(value);
  require(expected.has_value());
  auto copied = value;
  auto moved = std::move(copied);
  require(e::serialize_value(moved) == expected);
  copied = value;
  moved = std::move(copied);
  require(e::serialize_value(moved) == expected);
  auto independent = value;
  leaves(independent, [&](auto& member) {
    using M = std::remove_cvref_t<decltype(member)>;
    if constexpr (std::same_as<M, std::string>) member += "independent-copy";
  });
  require(e::serialize_value(value) == expected);
}

int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const std::string base = argv[1];
    // Source caller bytes die before view, serialization, copy and move use.
    const auto owned = [&](std::string_view path) {
      std::string bytes = read(base + "/" + std::string(path));
      auto value = e::LocalTrainingManifest::parse(bytes);
      require(value.has_value());
      return std::move(*value);
    };
    const auto check = [&](std::string_view path, std::size_t variant) {
      auto value = owned(path);
      require(value.view().index() == variant);
      const auto expected = e::serialize_value(value);
      require(expected.has_value());
      auto copied = value;
      auto moved = std::move(copied);
      copied = value;
      moved = std::move(copied);
      require(e::serialize_value(moved) == expected);
      auto taken = std::move(moved).take();
      require(e::serialize_value(e::LocalTrainingManifest{std::move(taken)}) ==
              expected);
      std::visit([](const auto& item) { dto_ownership(item); }, value.view());
      // Borrow valid until owner changes. Do not use borrowed reference after
      // move.
      const auto& view = value.view();
      require(view.index() == variant);
    };
    check("source-derived/historical-v1.from-R-pilot-test.json", 0);
    check("synthetic/historical-v1.permissive.json", 0);
    check("synthetic/manifest-v2.source-labelled.json", 1);
    check("synthetic/manifest-v2.permissive.json", 1);
    check("synthetic/manifest-v3.source-labelled.json", 2);
    check("synthetic/manifest-v3.horizon-u64-max.json", 2);
    check("original-v4/manifest.baseline.synthetic.v4.json", 3);
    check("original-v4/manifest.composed.synthetic.v4.json", 3);
    auto old = owned("source-derived/historical-v1.from-R-pilot-test.json");
    require(
        e::serialize_value(old) ==
        read(base + "/source-derived/historical-v1.compact-expectation.json"));
    auto local = e::ProductiveProfileBinding::parse(
        read(base + "/synthetic/profile-local-v2.source-labelled.json"));
    require(local.has_value());
    dto_ownership(*local);
    dto_ownership(local->native);
    auto m = e::ExecutionManifestV3::parse(
        read(base + "/synthetic/manifest-v3.source-labelled.json"));
    require(m.has_value());
    m->horizon_steps = 0;
    const auto raw = e::serialize_value(*m);
    require(raw.has_value());  // writer performs no semantic validation.
    require(e::decode_manifest_v3(*raw).has_value());
    require(!e::ExecutionManifestV3::parse(*raw));
    e::LocalTrainingManifest untrusted{*m};
    require(e::serialize_value(untrusted) == raw);
    m->schema = static_cast<e::ManifestV3Schema>(255);
    require(!e::serialize_value(*m));
    local->native.abi = std::string(1, static_cast<char>(0xff));
    require(!e::serialize_value(*local));
    require(!e::serialize_value(static_cast<e::Fallback>(255)));
    require(!e::serialize_value(static_cast<e::ManifestV1Schema>(255)));
    require(!e::serialize_value(static_cast<e::LocalProfileSchema>(255)));
    require(t::reply("Fallback\t0") == "helper_invalid");
    require(t::reply("Fallback\tFF") == "helper_invalid");
    require(t::reply("manifest_any_dto\t7b7d") == "helper_invalid");
    require(t::execute("manifest_v3_parse", std::string(8193, ' ')) ==
            "invalid_artifact");
    require(t::execute("manifest_v3_dto", std::string(65538, ' ')) ==
            "invalid_artifact");
    require(t::execute("manifest_v3_dto", std::string(65539, ' ')) ==
            "helper_invalid");
    auto long_record = e::decode_manifest_v2(
        read(base + "/synthetic/manifest-v2.source-labelled.json"));
    require(long_record.has_value());
    long_record->factory_sha256 = std::string(65539, 'x');
    const auto uncapped_writer = e::serialize_value(*long_record);
    require(uncapped_writer.has_value() &&
            uncapped_writer->size() > e::max_dto_bytes);
    const auto as_union = e::LocalTrainingManifest{*long_record};
    require(e::serialize_value(as_union) == uncapped_writer);
    std::cout << "m2g3_execution_readers_fixed_units_ok\n";
  } catch (...) {
    std::cerr << "m2g3_execution_readers_unit_failure\n";
    return 2;
  }
}
