#include "hooks.h"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "admission.h"
#include "bridge_identity.h"
#include "packing.h"

namespace nb = nanobind;
namespace akavion::verl {
namespace {
constexpr std::size_t kSnapshotBytes = 131072;
constexpr std::size_t kModelSnapshotBytes = std::size_t{8} * 1024 * 1024;
constexpr std::size_t kModelSnapshotNodes = 262144;
constexpr std::size_t kMaxRanks = 4096;
constexpr const char* kState = "_akavion_verl_state";
constexpr const char* kMarker = "akavion_verl_generation";
struct Failure {
  const char* reason;
};
void require(bool okay, const char* reason = "verl_runtime_custody") {
  if (!okay) {
    if (PyErr_Occurred()) throw nb::python_error();
    throw Failure{reason};
  }
}
nb::object object(nb::handle value) { return nb::borrow<nb::object>(value); }
nb::module_ module(const char* name) { return nb::module_::import_(name); }
nb::object item(nb::handle value, const char* key) {
  return object(value)[nb::str(key)];
}
nb::object attr(nb::handle value, const char* key) {
  return object(value).attr(key);
}
nb::object get(nb::handle value, const char* key,
               nb::handle fallback = nb::none()) {
  return attr(value, "get")(key, fallback);
}
std::string text(nb::handle value, std::size_t limit = kSnapshotBytes,
                 bool exact = true) {
  require(
      exact ? PyUnicode_CheckExact(value.ptr()) : PyUnicode_Check(value.ptr()),
      "verl_value_type");
  const auto length = PyUnicode_GetLength(value.ptr());
  require(length >= 0 && static_cast<std::size_t>(length) <= limit,
          "verl_value_limit");
  Py_ssize_t bytes{};
  const auto* data = PyUnicode_AsUTF8AndSize(value.ptr(), &bytes);
  require(
      data != nullptr && bytes >= 0 && static_cast<std::size_t>(bytes) <= limit,
      "verl_value_limit");
  return {data, static_cast<std::size_t>(bytes)};
}
bool truthy(nb::handle value) {
  const auto result = PyObject_IsTrue(value.ptr());
  require(result >= 0, "verl_value_type");
  return result != 0;
}
bool boolean(nb::handle value) {
  require(PyBool_Check(value.ptr()), "verl_value_type");
  return value.ptr() == Py_True;
}
std::uint64_t integer(nb::handle value, std::uint64_t maximum = 2147483647) {
  require(PyLong_CheckExact(value.ptr()), "verl_value_type");
  const auto number = PyLong_AsUnsignedLongLong(value.ptr());
  require(!PyErr_Occurred() && number <= maximum, "verl_integer_range");
  return number;
}
void bounded_tree(nb::handle value, std::size_t& budget, unsigned depth = 0) {
  require(budget > 0 && depth < 24, "verl_snapshot_limit");
  --budget;
  if (value.is_none() || PyBool_Check(value.ptr())) return;
  if (PyUnicode_CheckExact(value.ptr())) {
    const auto str = text(value, 16384);
    require(str.find("${") == std::string::npos, "verl_unresolved_config");
    return;
  }
  if (PyLong_CheckExact(value.ptr())) {
    // Do not constrain legitimate config integers to execution geometry bounds.
    require(PyObject_Size(
                attr(value, "to_bytes")(32, "big", nb::arg("signed") = true)
                    .ptr()) == 32,
            "verl_snapshot_integer");
    return;
  }
  if (PyFloat_CheckExact(value.ptr())) {
    require(std::isfinite(PyFloat_AS_DOUBLE(value.ptr())),
            "verl_snapshot_nonfinite");
    return;
  }
  if (PyDict_CheckExact(value.ptr())) {
    for (auto [key, child] : nb::borrow<nb::dict>(value)) {
      text(key, 256);
      bounded_tree(child, budget, depth + 1);
    }
    return;
  }
  if (PyList_CheckExact(value.ptr()) || PyTuple_CheckExact(value.ptr())) {
    for (auto child : nb::borrow<nb::iterable>(value))
      bounded_tree(child, budget, depth + 1);
    return;
  }
  throw Failure{"verl_snapshot_type"};
}
nb::object plain(nb::handle value) {
  auto omega = module("omegaconf").attr("OmegaConf");
  if (nb::cast<bool>(omega.attr("is_config")(value)))
    return omega.attr("to_container")(value, nb::arg("resolve") = false,
                                      nb::arg("throw_on_missing") = true);
  return object(value);
}
struct SnapshotLimits {
  std::size_t bytes{kSnapshotBytes};
  std::size_t nodes{8192};
};
std::string canonical(nb::handle value, SnapshotLimits limits = {}) {
  auto data = plain(value);
  std::size_t budget = limits.nodes;
  bounded_tree(data, budget);
  return text(
      module("json").attr("dumps")(
          data, nb::arg("sort_keys") = true, nb::arg("allow_nan") = false,
          nb::arg("separators") = nb::make_tuple(",", ":")),
      limits.bytes);
}
std::string digest(std::string_view bytes) {
  return text(module("hashlib")
                  .attr("sha256")(nb::bytes(bytes.data(), bytes.size()))
                  .attr("hexdigest")(),
              64);
}
nb::object import_function(const char* path, const char* name) {
  return module(path).attr(name);
}
nb::object find_code(nb::handle code, std::string_view qualified) {
  if (text(attr(code, "co_qualname"), 512) == qualified) return object(code);
  for (auto child : nb::borrow<nb::iterable>(attr(code, "co_consts"))) {
    if (nb::cast<bool>(
            module("builtins")
                .attr("isinstance")(child, module("types").attr("CodeType")))) {
      auto found = find_code(child, qualified);
      if (!found.is_none()) return found;
    }
  }
  return nb::none();
}
std::string source_root() {
  const auto file = module("verl").attr("__file__");
  return text(module("pathlib")
                  .attr("Path")(file)
                  .attr("resolve")()
                  .attr("parent")
                  .attr("parent")
                  .attr("__str__")());
}
struct FunctionIdentity {
  const char* path;
  const char* qualified;
};
void code_layer(nb::handle callable, FunctionIdentity identity) {
  const auto* path = identity.path;
  const auto* qualified = identity.qualified;
  auto function = object(callable);
  if (nb::hasattr(function, "__func__")) function = function.attr("__func__");
  auto expected_module = module(path);
  require(attr(function, "__globals__").is(expected_module.attr("__dict__")),
          "verl_loaded_method");
  require(
      text(attr(function, "__code__").attr("co_qualname"), 512) == qualified,
      "verl_loaded_method");
  auto file = module("pathlib")
                  .attr("Path")(expected_module.attr("__file__"))
                  .attr("resolve")();
  if (std::string_view(path).starts_with("verl.")) {
    std::string relative(path);
    std::ranges::replace(relative, '.', '/');
    relative += ".py";
    auto expected_path = module("pathlib")
                             .attr("Path")(source_root())
                             .attr("joinpath")(relative)
                             .attr("resolve")();
    require(
        PyObject_RichCompareBool(file.ptr(), expected_path.ptr(), Py_EQ) == 1,
        "verl_loaded_path");
  }
  const auto source = file.attr("read_bytes")();
  require(nb::len(source) <= 2097152, "verl_source_limit");
  auto code =
      module("builtins")
          .attr("compile")(source, file.attr("__str__")(), "exec",
                           nb::arg("dont_inherit") = true,
                           nb::arg("optimize") =
                               module("sys").attr("flags").attr("optimize"));
  auto expected = find_code(code, qualified);
  require(!expected.is_none() &&
              PyObject_RichCompareBool(function.attr("__code__").ptr(),
                                       expected.ptr(), Py_EQ) == 1,
          "verl_loaded_method");
}
void record_layer(nb::list* provenance, FunctionIdentity identity) {
  if (!provenance) return;
  auto bytes = module("pathlib")
                   .attr("Path")(module(identity.path).attr("__file__"))
                   .attr("read_bytes")();
  require(nb::len(bytes) <= 2097152, "verl_source_limit");
  provenance->append(nb::make_tuple(
      identity.path, identity.qualified,
      module("hashlib").attr("sha256")(bytes).attr("hexdigest")()));
}
// The optional list is borrowed only for this synchronous GIL-held traversal.
nb::object checked_leaf(nb::handle callable, nb::list* provenance = nullptr,
                        std::span<const FunctionIdentity> expected = {}) {
  std::size_t model_layers = 0;
  auto current = object(callable);
  if (nb::hasattr(current, "__func__")) current = current.attr("__func__");
  for (unsigned depth = 0; depth < 16; ++depth) {
    if (!nb::hasattr(current, "__wrapped__")) {
      require(model_layers == expected.size(), "verl_model_wrapper_order");
      return current;
    }
    const auto path = text(item(current.attr("__globals__"), "__name__"), 256);
    const auto name = text(current.attr("__code__").attr("co_qualname"), 512);
    const bool config_wrapper =
        path == "transformers.utils.generic" &&
        (name == "can_return_tuple.<locals>.wrapper" ||
         name == "merge_with_config_defaults.<locals>.wrapper");
    const bool outputs_wrapper =
        path == "transformers.utils.output_capturing" &&
        name == "capture_outputs.<locals>.wrapped_fn.<locals>.wrapper";
    const bool no_grad_wrapper =
        path == "torch.utils._contextlib" &&
        name == "context_decorator.<locals>.decorate_context";
    const bool rope_wrapper = path == "transformers.modeling_rope_utils" &&
                              name == "dynamic_rope_update.<locals>.wrapper";
    const bool ray_wrapper = path == "ray.util.tracing.tracing_helper" &&
                             name ==
                                 "_inject_tracing_into_class.<locals>.span_"
                                 "wrapper.<locals>._resume_span";
    const bool known =
        config_wrapper || outputs_wrapper || no_grad_wrapper || rope_wrapper ||
        ray_wrapper ||
        (path == "verl.single_controller.base.decorator" &&
         name == "register.<locals>.decorator.<locals>.inner") ||
        (path == "verl.utils.transferqueue_utils" &&
         name == "tqbridge.<locals>.decorator.<locals>.inner") ||
        (path == "verl.utils.profiler.profile" &&
         name == "DistProfiler.annotate.<locals>.decorator.<locals>.wrapper") ||
        (path == "verl.workers.engine_workers" &&
         name ==
             "_with_routing_replay_flag.<locals>.decorator.<locals>.wrapper");
    require(known, "verl_unknown_wrapper");
    if (config_wrapper || outputs_wrapper || no_grad_wrapper || rope_wrapper) {
      require(provenance != nullptr && model_layers < expected.size() &&
                  path == expected[model_layers].path &&
                  name == expected[model_layers].qualified,
              "verl_model_wrapper_order");
      ++model_layers;
    }
    if (!config_wrapper && !outputs_wrapper && !no_grad_wrapper &&
        !rope_wrapper)
      require(provenance == nullptr, "verl_unknown_wrapper");
    if (ray_wrapper) {
      const auto ray_ver = text(module("ray").attr("__version__"), 64);
      require(
          provenance == nullptr && (ray_ver == "2.55.1" || ray_ver == "2.60.1"),
          "verl_unknown_wrapper");
    }
    const FunctionIdentity layer{path.c_str(), name.c_str()};
    code_layer(current, layer);
    record_layer(provenance, layer);
    auto next = current.attr("__wrapped__");
    require(!next.is(current), "verl_unknown_wrapper");
    auto names = object(current.attr("__code__").attr("co_freevars"));
    auto cells = object(current.attr("__closure__"));
    auto cell = [&](const char* key) -> nb::object {
      for (std::size_t i = 0; i < nb::len(names); ++i)
        if (text(names[i], 256) == key) return cells[i].attr("cell_contents");
      throw Failure{"verl_wrapper_closure"};
    };
    require(cell(ray_wrapper    ? "method"
                 : rope_wrapper ? "rope_forward"
                                : "func")
                .is(next),
            "verl_wrapper_closure");
    if (config_wrapper || ray_wrapper)
      require(nb::len(names) == 1, "verl_wrapper_closure");
    if (outputs_wrapper) {
      require(nb::len(names) == 2 && boolean(cell("tie_last_hidden_states")),
              "verl_wrapper_closure");
    }
    if (no_grad_wrapper) {
      require(nb::len(names) == 2, "verl_wrapper_closure");
      auto factory = cell("ctx_factory");
      require(nb::hasattr(factory, "__self__") &&
                  module("builtins")
                      .attr("type")(factory.attr("__self__"))
                      .is(module("torch.autograd.grad_mode").attr("no_grad")),
              "verl_wrapper_closure");
      code_layer(factory, FunctionIdentity{"torch.utils._contextlib",
                                           "_DecoratorContextManager.clone"});
    }
    if (rope_wrapper) {
      require(nb::len(names) == 3, "verl_wrapper_closure");
      for (const auto* helper :
           {"dynamic_frequency_update", "longrope_frequency_update"}) {
        auto function = cell(helper);
        require(attr(function, "__closure__").is_none() &&
                    !nb::hasattr(function, "__wrapped__"),
                "verl_wrapper_closure");
        const auto qualified =
            std::string("dynamic_rope_update.<locals>.") + helper;
        code_layer(function,
                   FunctionIdentity{"transformers.modeling_rope_utils",
                                    qualified.c_str()});
      }
    }
    current = next;
    if (nb::hasattr(current, "__func__")) current = current.attr("__func__");
  }
  throw Failure{"verl_wrapper_depth"};
}
void loaded_function(nb::handle callable, FunctionIdentity identity) {
  code_layer(checked_leaf(callable), identity);
}
void pinned_sources(bool check_megatron = false) {
  auto bridge = module("akavion_verl_bridge");
  auto bridge_bytes = module("pathlib")
                          .attr("Path")(bridge.attr("__file__"))
                          .attr("read_bytes")();
  require(
      nb::len(bridge_bytes) < 65536 && text(module("hashlib")
                                                .attr("sha256")(bridge_bytes)
                                                .attr("hexdigest")(),
                                            64) == kBridgeSha256,
      "verl_bridge_source");
  loaded_function(bridge.attr("loss"),
                  FunctionIdentity{"akavion_verl_bridge", "loss"});
  auto root = module("pathlib").attr("Path")(source_root());
  auto verify_pin = [&](const SourcePin& pin) {
    auto path = root.attr("joinpath")(nb::str(pin.path.data(), pin.path.size()))
                    .attr("resolve")();
    require(nb::cast<bool>(path.attr("is_relative_to")(root)),
            "verl_source_path");
    require(integer(path.attr("stat")().attr("st_size"), 2097152) <= 2097152,
            "verl_source_limit");
    auto bytes = path.attr("read_bytes")();
    const auto size = nb::len(bytes);
    std::string prefix = "blob " + std::to_string(size);
    prefix += '\0';
    auto hasher =
        module("hashlib").attr("sha1")(nb::bytes(prefix.data(), prefix.size()));
    hasher.attr("update")(bytes);
    require(text(hasher.attr("hexdigest")(), 40) == pin.git_blob_sha1,
            "verl_source_identity");
  };
  for (const auto& pin : source_pins()) verify_pin(pin);
  if (check_megatron) {
    for (const auto& pin : megatron_source_pins()) verify_pin(pin);
    loaded_function(
        module("verl.workers.engine.megatron.transformer_impl")
            .attr("MegatronEngine")
            .attr("forward_backward_batch"),
        FunctionIdentity{"verl.workers.engine.megatron.transformer_impl",
                         "MegatronEngine.forward_backward_batch"});
  }
  const std::array methods{
      std::array{"verl.trainer.ppo.v1.trainer_base", "PPOTrainer",
                 "_compute_old_log_prob"},
      std::array{"verl.trainer.ppo.v1.trainer_base", "PPOTrainer",
                 "_update_actor"},
      std::array{"verl.trainer.ppo.v1.trainer_base", "PPOTrainer",
                 "_step_once"},
      std::array{"verl.workers.engine_workers", "ActorRolloutRefWorker",
                 "set_loss_fn"},
      std::array{"verl.workers.engine_workers", "ActorRolloutRefWorker",
                 "update_actor"},
      std::array{"verl.workers.engine_workers", "TrainingWorker",
                 "train_mini_batch"},
      std::array{"verl.workers.engine_workers", "TrainingWorker",
                 "train_batch"},
      std::array{"verl.workers.engine.base", "BaseEngine", "train_batch"}};
  for (const auto& entry : methods) {
    const auto qualified = std::string(entry[1]) + "." + entry[2];
    loaded_function(module(entry[0]).attr(entry[1]).attr(entry[2]),
                    FunctionIdentity{entry[0], qualified.c_str()});
  }
  for (const auto* function : {"ppo_loss"})
    loaded_function(module("verl.workers.utils.losses").attr(function),
                    FunctionIdentity{"verl.workers.utils.losses", function});
  auto core = module("verl.trainer.ppo.core_algos");
  auto loss_globals = module("verl.workers.utils.losses").attr("__dict__");
  for (const auto* name : {"get_policy_loss_fn", "compute_policy_loss_vanilla",
                           "agg_loss", "kl_penalty"}) {
    loaded_function(core.attr(name),
                    FunctionIdentity{"verl.trainer.ppo.core_algos", name});
    if (std::string_view(name) != "compute_policy_loss_vanilla")
      require(item(loss_globals, name).is(core.attr(name)),
              "verl_loss_dependency");
  }
  require(core.attr("get_policy_loss_fn")("vanilla").is(
              core.attr("compute_policy_loss_vanilla")),
          "verl_loss_dependency");
  loaded_function(
      module("verl.trainer.distillation").attr("is_distillation_enabled"),
      FunctionIdentity{"verl.trainer.distillation.losses",
                       "is_distillation_enabled"});
  for (const auto* function : {"no_padding_2_padding", "response_to_nested"})
    loaded_function(module("verl.workers.utils.padding").attr(function),
                    FunctionIdentity{"verl.workers.utils.padding", function});
}
void stack() {
  const auto python = module("sys").attr("version_info");
  require(integer(python[0], 100) == 3 && integer(python[1], 100) == 12,
          "verl_stack_identity");
  // TorchVersion is a str subclass. Read its immutable Unicode storage
  // directly; do not call a potentially overridden __str__ or rich comparison
  // method.
  const auto version = text(module("torch").attr("__version__"), 64, false);
  const auto tf_version = text(module("transformers").attr("__version__"), 64);
  const auto td_version = text(module("tensordict").attr("__version__"), 64);
  const auto ray_version = text(module("ray").attr("__version__"), 64);
  const auto oc_version = text(module("omegaconf").attr("__version__"), 64);
  const auto hydra_version = text(module("hydra").attr("__version__"), 64);
  const bool fsdp_stack = (version == "2.11.0" || version == "2.11.0+cpu" ||
                           version == "2.11.0+cu130") &&
                          tf_version == "5.9.0" && td_version == "0.10.0" &&
                          ray_version == "2.55.1" && oc_version == "2.3.1" &&
                          hydra_version == "1.3.3";
  const bool megatron_cu13_stack =
      version == "2.14.0+cu130" && tf_version == "5.16.1" &&
      td_version == "0.14.2" && ray_version == "2.60.1" &&
      oc_version == "2.3.1" && hydra_version == "1.3.4";
  require(fsdp_stack || megatron_cu13_stack, "verl_stack_identity");
  auto distribution =
      module("importlib.metadata").attr("distribution")("transferqueue");
  require(text(distribution.attr("version"), 64) == "0.1.9.dev0",
          "verl_stack_identity");
  auto direct = text(distribution.attr("read_text")("direct_url.json"), 4096);
  auto identity = module("json").attr("loads")(direct);
  require(text(item(item(identity, "vcs_info"), "commit_id"), 40) ==
              "434f8c476b4be24bc087e6e95070e64efcc739f9",
          "verl_stack_identity");
}
nb::dict config_snapshot(nb::handle actor_ref) {
  nb::dict snapshot;
  snapshot["actor"] = plain(attr(actor_ref, "actor"));
  snapshot["model"] = plain(attr(actor_ref, "model"));
  nb::dict rollout;
  for (const auto* key :
       {"n", "temperature", "log_prob_micro_batch_size_per_gpu",
        "log_prob_use_dynamic_bsz", "log_prob_max_token_len_per_gpu"})
    rollout[nb::str(key)] = get(attr(actor_ref, "rollout"), key);
  snapshot["rollout"] = rollout;
  return snapshot;
}
struct ModelIdentity {
  std::string_view origin;
  std::string_view name;
};
std::vector<FunctionIdentity> model_wrappers(ModelIdentity identity) {
  const auto [origin, name] = identity;
  if (origin == "transformers.models.llama.modeling_llama" ||
      origin == "transformers.models.qwen3.modeling_qwen3") {
    if (name == "LlamaForCausalLM" || name == "Qwen3ForCausalLM")
      return {
          {"transformers.utils.generic", "can_return_tuple.<locals>.wrapper"}};
    if (name == "LlamaModel" || name == "Qwen3Model")
      return {{"transformers.utils.generic",
               "merge_with_config_defaults.<locals>.wrapper"},
              {"transformers.utils.output_capturing",
               "capture_outputs.<locals>.wrapped_fn.<locals>.wrapper"}};
    if (name == "LlamaRotaryEmbedding" || name == "Qwen3RotaryEmbedding")
      return {{"torch.utils._contextlib",
               "context_decorator.<locals>.decorate_context"},
              {"transformers.modeling_rope_utils",
               "dynamic_rope_update.<locals>.wrapper"}};
  }
  return {};
}
nb::object model_config_json(nb::handle config) {
  auto result = config.attr("to_dict")();
  auto labels = get(result, "id2label");
  if (!labels.is_none()) {
    require(PyDict_CheckExact(labels.ptr()) && nb::len(labels) <= 4096,
            "verl_model_config_projection");
    nb::dict normalized;
    for (auto [key, value] : nb::borrow<nb::dict>(labels)) {
      // PreTrainedConfig converts this particular JSON map to integer keys.
      // Require that library shape, then encode its decimal JSON object keys.
      require(PyLong_CheckExact(key.ptr()), "verl_model_config_projection");
      auto name = module("builtins").attr("str")(key);
      text(name, 256);
      normalized[name] = value;
    }
    result["id2label"] = normalized;
  }
  return result;
}
nb::object lora_config_json(nb::handle config) {
  loaded_function(
      config.attr("to_dict"),
      FunctionIdentity{"peft.tuners.lora.config", "LoraConfig.to_dict"});
  auto raw = config.attr("to_dict")();
  require(PyDict_CheckExact(raw.ptr()), "verl_lora_config");
  for (const auto* key : {"target_modules", "exclude_modules"}) {
    auto value = get(raw, key);
    if (PySet_CheckExact(value.ptr())) {
      for (auto entry : nb::borrow<nb::iterable>(value)) text(entry, 128);
      raw[nb::str(key)] = module("builtins").attr("sorted")(value);
    }
  }
  for (const auto* key : {"task_type", "peft_type"}) {
    auto value = get(raw, key);
    if (!value.is_none() && !PyUnicode_CheckExact(value.ptr()))
      raw[nb::str(key)] = attr(value, "value");
  }
  auto runtime = attr(config, "runtime_config");
  require(!boolean(attr(runtime, "ephemeral_gpu_offload")), "verl_lora_config");
  raw["runtime_config"] = module("dataclasses").attr("asdict")(runtime);
  // The general bounded JSON validator rejects all remaining foreign objects.
  static_cast<void>(canonical(raw));
  return raw;
}
nb::dict model_facts(nb::handle model, nb::handle hf) {
  require(nb::cast<bool>(module("builtins")
                             .attr("isinstance")(
                                 model, module("torch.nn").attr("Module"))),
          "verl_model_unknown");
  auto hf_type = module("builtins").attr("type")(hf);
  const bool llama =
      hf_type.is(module("transformers.models.llama.configuration_llama")
                     .attr("LlamaConfig"));
  const bool qwen =
      !llama &&
      hf_type.is(module("transformers.models.qwen3.configuration_qwen3")
                     .attr("Qwen3Config"));
  require(llama || qwen, "verl_model_unknown");
  auto unwrapped = object(model);
  for (unsigned wrappers = 0; wrappers < 4; ++wrappers) {
    const auto origin = text(
        module("builtins").attr("type")(unwrapped).attr("__module__"), 256);
    if (!origin.starts_with("torch.distributed.fsdp.")) break;
    unwrapped = unwrapped.attr("module");
  }
  nb::object lora = nb::none();
  if (text(module("builtins").attr("type")(unwrapped).attr("__module__"), 256)
          .starts_with("peft.")) {
    require(text(module("importlib.metadata").attr("version")("peft"), 64) ==
                    "0.19.1" &&
                module("builtins")
                    .attr("type")(unwrapped)
                    .is(module("peft.peft_model").attr("PeftModelForCausalLM")),
            "verl_lora_config");
    auto configs = attr(unwrapped, "peft_config");
    require(PyDict_CheckExact(configs.ptr()) && nb::len(configs) == 1 &&
                nb::borrow<nb::dict>(configs).contains("default"),
            "verl_lora_config");
    auto config = item(configs, "default");
    require(module("builtins")
                .attr("type")(config)
                .is(module("peft.tuners.lora.config").attr("LoraConfig")),
            "verl_lora_config");
    auto targets = module("builtins")
                       .attr("sorted")(nb::make_tuple(
                           "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                           "up_proj", "down_proj"));
    auto expected = module("peft").attr("LoraConfig")(
        nb::arg("task_type") = "CAUSAL_LM", nb::arg("r") = attr(config, "r"),
        nb::arg("lora_alpha") = attr(config, "lora_alpha"),
        nb::arg("lora_dropout") = 0.0, nb::arg("bias") = "none",
        nb::arg("target_modules") = targets);
    require(integer(attr(config, "r"), 1024) > 0 &&
                integer(attr(config, "lora_alpha"), 65536) > 0,
            "verl_lora_config");
    lora = lora_config_json(config);
    auto lora_projection = module("builtins").attr("dict")(lora);
    auto expected_projection =
        module("builtins").attr("dict")(lora_config_json(expected));
    // get_peft_model annotates the already-loaded base model path. It does
    // not control its forward; retain the value in the frozen snapshot.
    lora_projection.attr("pop")("base_model_name_or_path", nb::none());
    expected_projection.attr("pop")("base_model_name_or_path", nb::none());
    require(
        canonical(lora_projection) == canonical(expected_projection) &&
            canonical(attr(unwrapped, "active_adapters")) == "[\"default\"]",
        "verl_lora_config");
    unwrapped = attr(attr(unwrapped, "base_model"), "model");
  }
  const auto* model_module = qwen ? "transformers.models.qwen3.modeling_qwen3"
                                  : "transformers.models.llama.modeling_llama";
  require(module("builtins")
              .attr("type")(unwrapped)
              .is(module(model_module)
                      .attr(qwen ? "Qwen3ForCausalLM" : "LlamaForCausalLM")),
          "verl_model_unknown");
  auto config_method = checked_leaf(hf.attr("to_dict"));
  if (nb::hasattr(config_method, "__func__"))
    config_method = config_method.attr("__func__");
  const auto config_module = text(config_method.attr("__module__"), 256);
  const auto config_name = text(config_method.attr("__qualname__"), 512);
  require(config_module.starts_with("transformers."), "verl_custom_model");
  loaded_function(config_method,
                  FunctionIdentity{config_module.c_str(), config_name.c_str()});
  auto realized_hf = attr(unwrapped, "config");
  require(module("builtins").attr("type")(realized_hf).is(hf_type),
          "verl_model_unknown");
  loaded_function(realized_hf.attr("to_dict"),
                  FunctionIdentity{config_module.c_str(), config_name.c_str()});
  auto declared = model_config_json(hf);
  auto config = model_config_json(realized_hf);
  for (const auto& value : {declared, config}) {
    auto rope = get(value, "rope_parameters");
    require(PyDict_CheckExact(rope.ptr()) &&
                text(get(rope, "rope_type"), 64) == "default",
            "verl_rope_type");
  }
  auto declared_projection = module("builtins").attr("dict")(declared);
  auto realized_projection = module("builtins").attr("dict")(config);
  // from_pretrained may deep-copy configuration. Compare all realized fields,
  // excluding only library provenance strings that do not control a forward.
  for (const auto* field :
       {"_name_or_path", "transformers_version", "_commit_hash"}) {
    declared_projection.attr("pop")(field, nb::none());
    realized_projection.attr("pop")(field, nb::none());
  }
  require(canonical(declared_projection) == canonical(realized_projection),
          "verl_model_config_projection");
  require(text(item(config, "model_type"), 64) == (qwen ? "qwen3" : "llama"),
          "verl_dense_model_required");
  for (const auto* key :
       {"auto_map", "num_local_experts", "num_experts", "router_jitter_noise"})
    require(!truthy(get(config, key, nb::none())), "verl_dense_model_required");
  std::size_t config_budget = 8192;
  bounded_tree(config, config_budget);
  for (auto [key, value] : nb::borrow<nb::dict>(config)) {
    const auto name = text(key, 256);
    if (name.find("drop") != std::string::npos ||
        name.find("jitter") != std::string::npos) {
      require((PyFloat_CheckExact(value.ptr()) &&
               PyFloat_AS_DOUBLE(value.ptr()) == 0) ||
                  (PyLong_CheckExact(value.ptr()) && integer(value) == 0) ||
                  value.is_none(),
              "verl_stochastic_model");
    }
  }
  nb::list modules;
  std::vector<std::string> validated_classes;
  for (auto pair : nb::borrow<nb::iterable>(model.attr("named_modules")())) {
    require(nb::len(modules) < 16384, "verl_model_limit");
    auto child = object(pair)[1];
    auto type = module("builtins").attr("type")(child);
    const auto origin = text(type.attr("__module__"), 256);
    const auto name = text(type.attr("__name__"), 256);
    const bool torch_layer =
        (origin == "torch.nn.modules.linear" && name == "Linear") ||
        (origin == "torch.nn.modules.sparse" && name == "Embedding") ||
        (origin == "torch.nn.modules.container" &&
         (name == "ModuleList" || name == "ModuleDict" ||
          name == "ParameterDict")) ||
        (origin == "torch.nn.modules.linear" && name == "Identity");
    const bool fsdp_layer =
        origin == "torch.distributed.fsdp.fully_sharded_data_parallel" &&
        name == "FullyShardedDataParallel";
    const bool llama_layer =
        origin == "transformers.models.llama.modeling_llama" &&
        (name == "LlamaForCausalLM" || name == "LlamaModel" ||
         name == "LlamaDecoderLayer" || name == "LlamaAttention" ||
         name == "LlamaMLP" || name == "LlamaRMSNorm" ||
         name == "LlamaRotaryEmbedding");
    const bool qwen_layer =
        origin == "transformers.models.qwen3.modeling_qwen3" &&
        (name == "Qwen3ForCausalLM" || name == "Qwen3Model" ||
         name == "Qwen3DecoderLayer" || name == "Qwen3Attention" ||
         name == "Qwen3MLP" || name == "Qwen3RMSNorm" ||
         name == "Qwen3RotaryEmbedding");
    const bool peft_layer =
        !lora.is_none() &&
        ((origin == "peft.peft_model" && name == "PeftModelForCausalLM") ||
         (origin == "peft.tuners.lora.model" && name == "LoraModel") ||
         (origin == "peft.tuners.lora.layer" && name == "Linear"));
    require(
        torch_layer || fsdp_layer || llama_layer || qwen_layer || peft_layer ||
            (origin == "transformers.activations" && name == "SiLUActivation"),
        "verl_custom_model");
    require(!nb::cast<bool>(
                attr(child, "__dict__").attr("__contains__")("forward")),
            "verl_custom_model");
    require(module(origin.c_str()).attr(name.c_str()).is(type),
            "verl_custom_model");
    if ((origin == "transformers.models.llama.modeling_llama" &&
         name == "LlamaRotaryEmbedding") ||
        (origin == "transformers.models.qwen3.modeling_qwen3" &&
         name == "Qwen3RotaryEmbedding"))
      require(text(attr(child, "rope_type"), 64) == "default",
              "verl_rope_type");
    if (origin == "peft.tuners.lora.layer" && name == "Linear") {
      nb::dict ranks, alphas, scales;
      ranks["default"] = item(lora, "r");
      alphas["default"] = item(lora, "lora_alpha");
      scales["default"] =
          static_cast<double>(integer(item(lora, "lora_alpha"))) /
          static_cast<double>(integer(item(lora, "r")));
      require(
          !boolean(attr(child, "disable_adapters")) &&
              nb::len(attr(child, "merged_adapters")) == 0 &&
              canonical(attr(child, "active_adapters")) == "[\"default\"]" &&
              canonical(attr(child, "r")) == canonical(ranks) &&
              canonical(attr(child, "lora_alpha")) == canonical(alphas) &&
              canonical(attr(child, "scaling")) == canonical(scales),
          "verl_lora_config");
    }
    if (nb::hasattr(child, "p")) {
      auto p = child.attr("p");
      require(
          (PyFloat_CheckExact(p.ptr()) && PyFloat_AS_DOUBLE(p.ptr()) == 0) ||
              (PyLong_CheckExact(p.ptr()) && integer(p) == 0),
          "verl_stochastic_model");
    }
    nb::list hook_sources;
    if (!origin.starts_with("torch.distributed.fsdp.")) {
      for (const auto* hook :
           {"_forward_hooks", "_forward_pre_hooks", "_backward_hooks"}) {
        auto registry = attr(child, hook);
        if (nb::len(registry) == 0) continue;
        require(!lora.is_none() && std::string_view(hook) == "_forward_hooks" &&
                    origin == "torch.nn.modules.sparse" &&
                    name == "Embedding" &&
                    child.is(unwrapped.attr("get_input_embeddings")()) &&
                    // Checkpointing, veRL's LoRA setup and PEFT each register
                    // the same input-grad hook in the pinned stack. Retain all
                    // three identities rather than removing customer hooks.
                    nb::len(registry) <= 4 &&
                    module("builtins")
                        .attr("type")(registry)
                        .is(module("collections").attr("OrderedDict")),
                "verl_custom_model");
        for (auto function :
             nb::borrow<nb::iterable>(registry.attr("values")())) {
          const auto identity =
              FunctionIdentity{"transformers.modeling_utils",
                               "PreTrainedModel.enable_input_require_grads.<"
                               "locals>.make_inputs_require_grads"};
          loaded_function(function, identity);
          record_layer(&hook_sources, identity);
        }
        require(nb::len(attr(child, "_forward_hooks_with_kwargs")) == 0 &&
                    nb::len(attr(child, "_forward_hooks_always_called")) == 0,
                "verl_custom_model");
      }
    }
    nb::list wrapper_sources;
    const auto expected = model_wrappers(ModelIdentity{origin, name});
    auto forward =
        checked_leaf(type.attr("forward"), &wrapper_sources, expected);
    const auto forward_module = text(forward.attr("__module__"), 256);
    const auto qualified = text(forward.attr("__qualname__"), 512);
    const bool container = origin == "torch.nn.modules.container";
    const auto expected_qualified =
        container ? std::string("_forward_unimplemented")
        : (origin == "peft.tuners.lora.model" && name == "LoraModel")
            ? std::string("BaseTuner.forward")
            : name + ".forward";
    const auto expected_module =
        container ? std::string("torch.nn.modules.module")
        : (origin == "peft.tuners.lora.model" && name == "LoraModel")
            ? std::string("peft.tuners.tuners_utils")
            : origin;
    require(
        qualified == expected_qualified && forward_module == expected_module,
        "verl_custom_model");
    auto class_key = origin;
    class_key += '.';
    class_key += name;
    if (std::ranges::find(validated_classes, class_key) ==
        validated_classes.end()) {
      require(forward_module.starts_with("torch.") ||
                  forward_module.starts_with("transformers.models.llama.") ||
                  forward_module.starts_with("transformers.models.qwen3.") ||
                  (peft_layer && forward_module.starts_with("peft.")) ||
                  (origin == "transformers.activations" &&
                   name == "SiLUActivation" &&
                   forward_module == "transformers.activations"),
              "verl_custom_model");
      loaded_function(
          forward, FunctionIdentity{forward_module.c_str(), qualified.c_str()});
      validated_classes.push_back(std::move(class_key));
    }
    auto source_file = module("pathlib").attr("Path")(
        module(forward_module.c_str()).attr("__file__"));
    auto source_bytes = source_file.attr("read_bytes")();
    require(nb::len(source_bytes) < 2097152, "verl_model_limit");
    modules.append(nb::make_tuple(
        object(pair)[0], origin, name,
        module("hashlib").attr("sha256")(source_bytes).attr("hexdigest")(),
        wrapper_sources, hook_sources));
  }
  nb::dict snapshot;
  snapshot["hf_config"] = config;
  snapshot["lora_config"] = lora;
  snapshot["modules"] = modules;
  return snapshot;
}
std::string megatron_model_snapshot(nb::handle worker) {
  auto engine = attr(attr(worker, "actor"), "engine");
  require(module("builtins")
              .attr("type")(engine)
              .is(module("verl.workers.engine.megatron.transformer_impl")
                      .attr("MegatronEngineWithLMHead")),
          "verl_worker_engine");
  auto model_config = attr(engine, "model_config");
  require(!boolean(get(model_config, "trust_remote_code", nb::bool_(true))),
          "verl_custom_model");
  require(!boolean(get(get(model_config, "mtp", nb::dict()), "enable",
                       nb::bool_(false))),
          "verl_custom_model");
  auto hf = attr(model_config, "hf_config");
  auto hf_type = module("builtins").attr("type")(hf);
  const bool llama =
      hf_type.is(module("transformers.models.llama.configuration_llama")
                     .attr("LlamaConfig"));
  const bool qwen =
      !llama &&
      hf_type.is(module("transformers.models.qwen3.configuration_qwen3")
                     .attr("Qwen3Config"));
  require(llama || qwen, "verl_model_unknown");
  auto config_method = checked_leaf(hf.attr("to_dict"));
  if (nb::hasattr(config_method, "__func__"))
    config_method = config_method.attr("__func__");
  const auto config_module = text(config_method.attr("__module__"), 256);
  const auto config_name = text(config_method.attr("__qualname__"), 512);
  require(config_module.starts_with("transformers."), "verl_custom_model");
  loaded_function(config_method,
                  FunctionIdentity{config_module.c_str(), config_name.c_str()});
  auto declared = model_config_json(hf);
  auto rope = get(declared, "rope_parameters");
  require(PyDict_CheckExact(rope.ptr()) &&
              text(get(rope, "rope_type"), 64) == "default",
          "verl_rope_type");
  require(text(item(declared, "model_type"), 64) == (qwen ? "qwen3" : "llama"),
          "verl_dense_model_required");
  for (const auto* key :
       {"auto_map", "num_local_experts", "num_experts", "router_jitter_noise"})
    require(!truthy(get(declared, key, nb::none())),
            "verl_dense_model_required");
  std::size_t config_budget = 8192;
  bounded_tree(declared, config_budget);
  for (auto [key, value] : nb::borrow<nb::dict>(declared)) {
    const auto name = text(key, 256);
    if (name.find("drop") != std::string::npos ||
        name.find("jitter") != std::string::npos) {
      require((PyFloat_CheckExact(value.ptr()) &&
               PyFloat_AS_DOUBLE(value.ptr()) == 0) ||
                  (PyLong_CheckExact(value.ptr()) && integer(value) == 0) ||
                  value.is_none(),
              "verl_stochastic_model");
    }
  }
  auto chunks = attr(engine, "module");
  require(PyList_CheckExact(chunks.ptr()) && nb::len(chunks) == 1,
          "verl_model_unknown");
  auto chunk = chunks[0];
  require(nb::cast<bool>(module("builtins")
                             .attr("isinstance")(
                                 chunk, module("torch.nn").attr("Module"))),
          "verl_model_unknown");
  nb::list modules;
  for (auto pair : nb::borrow<nb::iterable>(chunk.attr("named_modules")())) {
    require(nb::len(modules) < 16384, "verl_model_limit");
    auto child = object(pair)[1];
    auto type = module("builtins").attr("type")(child);
    const auto origin = text(type.attr("__module__"), 256);
    const auto name = text(type.attr("__name__"), 256);
    const bool known_origin =
        origin.starts_with("torch.") || origin.starts_with("megatron.") ||
        origin.starts_with("transformer_engine.") ||
        origin.starts_with("verl.") || origin.starts_with("peft.");
    require(known_origin, "verl_custom_model");
    require(!nb::cast<bool>(
                attr(child, "__dict__").attr("__contains__")("forward")),
            "verl_custom_model");
    if (nb::hasattr(child, "p")) {
      auto p = child.attr("p");
      require(
          (PyFloat_CheckExact(p.ptr()) && PyFloat_AS_DOUBLE(p.ptr()) == 0) ||
              (PyLong_CheckExact(p.ptr()) && integer(p) == 0),
          "verl_stochastic_model");
    }
    nb::list hook_sources;
    for (const auto* hook :
         {"_forward_hooks", "_forward_pre_hooks", "_backward_hooks"}) {
      auto registry = attr(child, hook);
      if (nb::len(registry) == 0) continue;
      for (auto fn : nb::borrow<nb::iterable>(registry.attr("values")())) {
        auto fn_obj = object(fn);
        if (nb::hasattr(fn_obj, "__func__")) fn_obj = fn_obj.attr("__func__");
        const auto fn_mod = text(fn_obj.attr("__module__"), 256);
        const auto fn_qual = text(fn_obj.attr("__qualname__"), 512);
        require(fn_mod.starts_with("megatron.") ||
                    fn_mod.starts_with("transformer_engine."),
                "verl_custom_model");
        hook_sources.append(nb::make_tuple(hook, fn_mod, fn_qual));
      }
    }
    modules.append(nb::make_tuple(object(pair)[0], origin, name, hook_sources));
  }
  nb::dict snapshot;
  snapshot["backend"] = "megatron";
  snapshot["hf_config"] = declared;
  snapshot["modules"] = modules;
  return digest(canonical(
      snapshot, {.bytes = kModelSnapshotBytes, .nodes = kModelSnapshotNodes}));
}
std::string model_snapshot(nb::handle worker, std::string_view actor_strategy) {
  if (actor_strategy == "megatron") return megatron_model_snapshot(worker);
  auto engine = attr(attr(worker, "actor"), "engine");
  require(module("builtins")
              .attr("type")(engine)
              .is(module("verl.workers.engine.fsdp.transformer_impl")
                      .attr("FSDPEngineWithLMHead")),
          "verl_worker_engine");
  auto model_config = attr(engine, "model_config");
  require(!boolean(get(model_config, "trust_remote_code", nb::bool_(true))),
          "verl_custom_model");
  const auto lora_rank =
      integer(get(model_config, "lora_rank", nb::int_(0)), 1024);
  require(!boolean(get(get(model_config, "mtp", nb::dict()), "enable",
                       nb::bool_(false))),
          "verl_custom_model");
  auto facts =
      model_facts(attr(engine, "module"), attr(model_config, "hf_config"));
  auto lora = item(facts, "lora_config");
  require((lora_rank == 0 && lora.is_none()) ||
              (lora_rank > 0 && !lora.is_none() &&
               integer(item(lora, "r")) == lora_rank &&
               integer(item(lora, "lora_alpha")) ==
                   integer(attr(model_config, "lora_alpha"))),
          "verl_lora_config");
  return digest(canonical(
      facts, {.bytes = kModelSnapshotBytes, .nodes = kModelSnapshotNodes}));
}

struct Lifecycle {
  bool busy{}, loss_busy{}, active{}, poisoned{}, released{};
  std::thread::id thread{};
};
struct ScheduleToggles {
  bool rescore_fusion{};
  bool row_packing{};
  bool witness_elision{};
  bool fast_weight_sync{};

  [[nodiscard]] bool uses_packing_hook() const noexcept {
    return row_packing || witness_elision;
  }
  [[nodiscard]] bool any() const noexcept {
    return rescore_fusion || row_packing || witness_elision || fast_weight_sync;
  }
};
struct WeightSyncCounts {
  std::uint64_t initial_syncs_elided{};
  std::uint64_t stationary_sync_skips{};
  std::uint64_t executed_syncs{};
};
constexpr std::array<const char*, 8> kPackingKeys{
    "packed_windows", "unpacked_windows",     "gradient_rows",
    "witness_rows",   "elided_witness_rows",  "probe_rows",
    "probe_windows",  "zero_filled_gradients"};
using PackingCounts = std::array<std::uint64_t, kPackingKeys.size()>;
nb::dict packing_counts(const PackingCounts& counts) {
  nb::dict result;
  for (std::size_t i = 0; i < counts.size(); ++i)
    result[kPackingKeys[i]] = counts[i];
  return result;
}
struct WorkerLease : Lifecycle {
  std::string id, key, config, model, realized, requested_strategy,
      actor_strategy;
  nb::object worker_ref, engine, original_loss, replacement;
  nb::object original_batch, packing_replacement, participating;
  nb::object packing_call, advantage_call;
  ScheduleToggles toggles{};
  PackingCounts packing{};
  std::uint64_t packing_updates{};
  std::uint64_t rank{}, world{}, dp{}, dp_rank{}, tp{1}, tp_rank{},
      generation{}, rows{};
  std::uint64_t verify_ns{}, verify_calls{};
  bool armed{}, observe{}, composed{}, engine_busy{};
};
struct WorkerMetrics {
  std::string model;
  std::uint64_t verify_ns{}, verify_calls{}, dp_rank{}, tp_rank{};
  PackingCounts packing{};
};
struct TrainerLease : Lifecycle {
  std::string id, config, trainer_config, reason, mode, requested_strategy,
      actor_strategy;
  nb::object group, trainer_ref;
  std::string batch_keys, batch_partition;
  std::vector<WorkerMetrics> worker_metrics;
  ScheduleToggles toggles{};
  WeightSyncCounts weight_sync{};
  std::uint64_t generation{}, rows{}, world{}, dp{}, tp{}, batch_step{},
      optimized_updates{}, baseline_forwards{}, skipped_forwards{}, horizon{};
  bool observe{}, baseline{}, fallback{}, pending{}, ready{}, composed{};
};
nb::dict leases() {
  return nb::cast<nb::dict>(module("_akavion_verl_cpp").attr("_worker_leases"));
}
std::string worker_key(nb::handle worker, std::string_view id) {
  return std::string(id) + ":" +
         std::to_string(integer(attr(worker, "rank"), kMaxRanks));
}
nb::object lease_owner(std::string_view id) {
  auto registry = leases();
  require(registry.contains(nb::str(id.data(), id.size())),
          "verl_worker_lease");
  return object(registry[nb::str(id.data(), id.size())]);
}
nb::dict trainer_leases() {
  return nb::cast<nb::dict>(
      module("_akavion_verl_cpp").attr("_trainer_leases"));
}
nb::object trainer_key(nb::handle trainer) {
  auto* key = PyLong_FromVoidPtr(trainer.ptr());
  if (key == nullptr) throw nb::python_error();
  return nb::steal<nb::object>(key);
}
nb::object trainer_owner(nb::handle trainer) {
  auto registry = trainer_leases();
  auto key = trainer_key(trainer);
  if (registry.contains(key)) return object(registry[key]);
  return attr(trainer, kState);
}
class LeaseUse {
 public:
  LeaseUse(nb::object owner, Lifecycle& state, bool nested_loss = false,
           bool allow_poison = false)
      : owner_(std::move(owner)),
        state_(state),
        nested_(nested_loss && state.busy),
        exceptions_(std::uncaught_exceptions()) {
    require(allow_poison || (!state.poisoned && !state.released),
            "verl_poisoned_lease");
    if (nested_) {
      require(state.active && !state.loss_busy &&
                  state.thread == std::this_thread::get_id(),
              "verl_reentrant_lease");
      state.loss_busy = true;
    } else {
      require(!state.busy, "verl_reentrant_lease");
      state.busy = true;
      state.thread = std::this_thread::get_id();
    }
  }
  ~LeaseUse() {
    if (std::uncaught_exceptions() > exceptions_) state_.poisoned = true;
    if (nested_)
      state_.loss_busy = false;
    else {
      state_.busy = false;
      state_.thread = {};
    }
  }
  LeaseUse(const LeaseUse&) = delete;
  LeaseUse& operator=(const LeaseUse&) = delete;

 private:
  nb::object owner_;
  Lifecycle& state_;
  bool nested_;
  int exceptions_;
};
bool control_error(const nb::python_error& error) {
  return error.matches(nb::handle(PyExc_KeyboardInterrupt)) ||
         error.matches(nb::handle(PyExc_SystemExit)) ||
         error.matches(nb::handle(PyExc_MemoryError));
}
bool control_exception(const std::exception_ptr& cause) {
  try {
    std::rethrow_exception(cause);
  } catch (const nb::python_error& error) {
    return control_error(error);
  } catch (const std::bad_alloc&) {
    return true;
  } catch (...) {
    return false;
  }
}
struct FailureChain {
  std::exception_ptr original;
  std::exception_ptr cleanup;
};
void attach_python_cause(const FailureChain& chain) noexcept {
  const auto& original = chain.original;
  const auto& cleanup = chain.cleanup;
  try {
    nb::object before;
    try {
      std::rethrow_exception(original);
    } catch (const nb::python_error& error) {
      before = nb::borrow(error.value());
    } catch (const Failure& error) {
      before = nb::steal<nb::object>(
          PyObject_CallFunction(PyExc_ValueError, "s", error.reason));
      if (!before.is_valid()) {
        PyErr_Clear();
        return;
      }
    } catch (...) {
      return;
    }
    try {
      std::rethrow_exception(cleanup);
    } catch (const nb::python_error& after) {
      auto tail = nb::borrow<nb::object>(after.value());
      std::array<PyObject*, 16> seen{};
      for (std::size_t depth = 0; depth < seen.size(); ++depth) {
        if (tail.is(before) ||
            std::ranges::find(seen, tail.ptr()) != seen.end())
          return;
        seen[depth] = tail.ptr();
        auto next = nb::steal<nb::object>(PyException_GetCause(tail.ptr()));
        if (!next.is_valid()) {
          PyException_SetCause(tail.ptr(), before.release().ptr());
          return;
        }
        tail = std::move(next);
      }
    } catch (...) {
      return;  // Non-Python cleanup has no Python exception object to annotate.
    }
  } catch (...) {
    // Diagnostics cannot turn failed cleanup into success or replace a primary
    // control exception (the caller preserves those before reaching this code).
    PyErr_Clear();
  }
}

bool control_value(nb::handle cause) noexcept {
  return PyErr_GivenExceptionMatches(cause.ptr(), PyExc_KeyboardInterrupt) ||
         PyErr_GivenExceptionMatches(cause.ptr(), PyExc_SystemExit) ||
         PyErr_GivenExceptionMatches(cause.ptr(), PyExc_MemoryError);
}
void trainer_owned(nb::handle trainer, nb::handle owner) {
  require(nb::cast<TrainerLease&>(owner).trainer_ref().is(trainer) &&
              attr(trainer, kState).is(owner),
          "verl_trainer_owner_changed");
}
void worker_owned(const WorkerLease& state, nb::handle owner) {
  auto registry = leases();
  require(registry.contains(nb::str(state.key.c_str())) &&
              object(registry[nb::str(state.key.c_str())]).is(owner),
          "verl_worker_owner_changed");
  auto worker = state.worker_ref();
  require(!worker.is_none() && attr(worker, "_akavion_worker_state").is(owner),
          "verl_worker_owner_changed");
}
void restore_batch(WorkerLease& state) {
  if (!state.toggles.uses_packing_hook() || state.observe) return;
  auto dictionary = attr(state.engine, "__dict__");
  if (nb::cast<bool>(
          dictionary.attr("__contains__")("forward_backward_batch"))) {
    require(attr(state.engine, "forward_backward_batch")
                .is(state.packing_replacement),
            "verl_restore_engine_failed");
    if (PyObject_DelAttrString(state.engine.ptr(), "forward_backward_batch") !=
        0)
      throw nb::python_error();
  }
  auto restored = attr(state.engine, "forward_backward_batch");
  require(
      attr(restored, "__self__").is(state.engine) &&
          attr(restored, "__func__").is(attr(state.original_batch, "__func__")),
      "verl_restore_engine_failed");
}
void worker_unchanged(nb::handle worker, WorkerLease& state) {
  require(state.worker_ref().is(worker), "verl_worker_owner");
  loaded_function(attr(worker, "set_loss_fn"),
                  FunctionIdentity{"verl.workers.engine_workers",
                                   "ActorRolloutRefWorker.set_loss_fn"});
  loaded_function(attr(attr(worker, "actor"), "set_loss_fn"),
                  FunctionIdentity{"verl.workers.engine_workers",
                                   "TrainingWorker.set_loss_fn"});
  require(attr(attr(worker, "actor"), "engine").is(state.engine),
          "verl_worker_engine");
  loaded_function(attr(attr(worker, "actor"), "train_mini_batch"),
                  FunctionIdentity{"verl.workers.engine_workers",
                                   "TrainingWorker.train_mini_batch"});
  loaded_function(attr(attr(worker, "actor"), "train_batch"),
                  FunctionIdentity{"verl.workers.engine_workers",
                                   "TrainingWorker.train_batch"});
  loaded_function(
      state.engine.attr("train_batch"),
      FunctionIdentity{"verl.workers.engine.base", "BaseEngine.train_batch"});
  for (const auto* name :
       {"forward_backward_batch", "forward_step", "optimizer_step",
        "optimizer_zero_grad", "train_batch"}) {
    if (std::string_view(name) == "forward_backward_batch" &&
        state.toggles.uses_packing_hook() && !state.observe) {
      require(attr(state.engine, name).is(state.packing_replacement),
              "verl_worker_engine");
      if (state.actor_strategy == "megatron") {
        loaded_function(
            state.original_batch,
            FunctionIdentity{"verl.workers.engine.megatron.transformer_impl",
                             "MegatronEngine.forward_backward_batch"});
      } else {
        loaded_function(
            state.original_batch,
            FunctionIdentity{"verl.workers.engine.fsdp.transformer_impl",
                             "FSDPEngine.forward_backward_batch"});
      }
      continue;
    }
    require(!nb::cast<bool>(
                attr(state.engine, "__dict__").attr("__contains__")(name)),
            "verl_worker_engine");
  }
  require(attr(attr(worker, "actor"), "loss_fn").is(state.replacement),
          "verl_worker_loss");
  require(canonical(config_snapshot(attr(worker, "config"))) == state.config,
          "verl_worker_config");
  auto actor = attr(worker, "actor");
  auto engine_config = attr(actor, "engine_config");
  require(!boolean(attr(engine_config, "forward_only")), "verl_worker_engine");
  require(text(attr(engine_config, "strategy"), 64) == state.actor_strategy,
          "verl_worker_engine");
  if (state.actor_strategy == "fsdp") {
    require(integer(get(engine_config, "ulysses_sequence_parallel_size",
                        nb::int_(1))) == 1,
            "verl_worker_engine");
  } else {
    auto mpu = module("megatron.core.parallel_state");
    require(integer(mpu.attr("get_tensor_model_parallel_world_size")(),
                    kMaxRanks) == state.tp &&
                integer(mpu.attr("get_tensor_model_parallel_rank")(),
                        kMaxRanks) == state.tp_rank,
            "verl_worker_topology");
  }
  require(integer(state.engine.attr("get_data_parallel_size")(), kMaxRanks) ==
                  state.dp &&
              integer(state.engine.attr("get_data_parallel_rank")(),
                      kMaxRanks) == state.dp_rank,
          "verl_worker_topology");
}
nb::dict report(const WorkerLease& state) {
  nb::dict result;
  result["schema"] = "akavion.verl-worker-custody.v1";
  result["lease_id"] = state.id;
  result["config_sha256"] = digest(state.config);
  result["model_sha256"] = state.model;
  result["verify_worker_ns"] = state.verify_ns;
  result["verify_worker_calls"] = state.verify_calls;
  result["rank"] = state.rank;
  result["world_size"] = state.world;
  result["dp_size"] = state.dp;
  result["dp_rank"] = state.dp_rank;
  result["tp_size"] = state.tp;
  result["tp_rank"] = state.tp_rank;
  result["generation"] = state.generation;
  result["ready"] = true;
  if (state.toggles.uses_packing_hook())
    result["packing_counts"] = packing_counts(state.packing);
  return result;
}
void retain_worker_metrics(nb::handle value, std::uint64_t rank,
                           TrainerLease& state) {
  if (state.worker_metrics.empty())
    state.worker_metrics.resize(static_cast<std::size_t>(state.world));
  auto& prior = state.worker_metrics[static_cast<std::size_t>(rank)];
  const auto model = text(item(value, "model_sha256"), 64);
  const auto ns = integer(item(value, "verify_worker_ns"),
                          std::numeric_limits<std::uint64_t>::max());
  const auto calls = integer(item(value, "verify_worker_calls"));
  require(model.size() == 64 && (prior.model.empty() || prior.model == model) &&
              ns >= prior.verify_ns && calls >= prior.verify_calls,
          "verl_worker_reports");
  std::uint64_t dp_rank = prior.dp_rank;
  std::uint64_t tp_rank = prior.tp_rank;
  if (nb::borrow<nb::dict>(value).contains("dp_rank"))
    dp_rank = integer(item(value, "dp_rank"), kMaxRanks);
  if (nb::borrow<nb::dict>(value).contains("tp_rank"))
    tp_rank = integer(item(value, "tp_rank"), kMaxRanks);
  PackingCounts packing{};
  if (state.toggles.uses_packing_hook()) {
    auto incoming = item(value, "packing_counts");
    require(PyDict_CheckExact(incoming.ptr()) &&
                nb::len(incoming) == packing.size(),
            "verl_worker_reports");
    for (std::size_t i = 0; i < packing.size(); ++i) {
      packing[i] = integer(item(incoming, kPackingKeys[i]),
                           std::numeric_limits<std::uint64_t>::max());
      require(packing[i] >= prior.packing[i], "verl_worker_reports");
    }
  }
  prior = WorkerMetrics{model, ns, calls, dp_rank, tp_rank, packing};
}
void reports(nb::handle values, TrainerLease& state) {
  require(PyList_CheckExact(values.ptr()) && nb::len(values) == state.world,
          "verl_worker_reports");
  std::vector<bool> seen(static_cast<std::size_t>(state.world));
  std::vector<bool> seen_mesh(static_cast<std::size_t>(state.world));
  std::uint64_t expected_dp = state.dp;
  std::uint64_t expected_tp = state.tp;
  for (auto value : nb::borrow<nb::list>(values)) {
    require(PyDict_CheckExact(value.ptr()) &&
                nb::len(value) == (state.toggles.uses_packing_hook() ? 15 : 14),
            "verl_worker_reports");
    require(
        text(item(value, "schema"), 64) == "akavion.verl-worker-custody.v1" &&
            text(item(value, "lease_id"), 64) == state.id &&
            text(item(value, "config_sha256"), 64) == digest(state.config) &&
            boolean(item(value, "ready")),
        "verl_worker_reports");
    const auto rank = integer(item(value, "rank"), kMaxRanks);
    require(rank < state.world && !seen[static_cast<std::size_t>(rank)],
            "verl_worker_reports");
    seen[static_cast<std::size_t>(rank)] = true;
    const auto dp_size = integer(item(value, "dp_size"), kMaxRanks);
    const auto dp_rank = integer(item(value, "dp_rank"), kMaxRanks);
    const auto tp_size = integer(item(value, "tp_size"), kMaxRanks);
    const auto tp_rank = integer(item(value, "tp_rank"), kMaxRanks);
    require(integer(item(value, "world_size"), kMaxRanks) == state.world &&
                dp_size > 0 && tp_size > 0 &&
                dp_size * tp_size == state.world && dp_rank < dp_size &&
                tp_rank < tp_size &&
                integer(item(value, "generation")) == state.generation,
            "verl_worker_reports");
    if (expected_dp == 0) {
      expected_dp = dp_size;
      expected_tp = tp_size;
    } else {
      require(dp_size == expected_dp && tp_size == expected_tp,
              "verl_worker_reports");
    }
    const auto mesh_index =
        static_cast<std::size_t>(dp_rank * tp_size + tp_rank);
    require(mesh_index < seen_mesh.size() && !seen_mesh[mesh_index],
            "verl_worker_reports");
    seen_mesh[mesh_index] = true;
    retain_worker_metrics(value, rank, state);
  }
  if (state.toggles.uses_packing_hook() && !state.observe)
    require(expected_dp == 1, "verl_packing_capability");
  state.dp = expected_dp;
  state.tp = expected_tp;
}
nb::dict runtime_facts(nb::handle trainer,
                       const std::string& requested_strategy) {
  auto config = attr(trainer, "config");
  auto ref = attr(config, "actor_rollout_ref");
  auto actor = attr(ref, "actor");
  auto algorithm = attr(config, "algorithm");
  nb::dict c;
  c["use_v1"] = attr(attr(config, "trainer"), "use_v1");
  c["trainer_mode"] = attr(trainer, "trainer_mode");
  c["adv_estimator"] = attr(algorithm, "adv_estimator");
  for (const auto* key :
       {"ppo_epochs", "ppo_mini_batch_size", "calculate_sum_pi_squared",
        "use_dynamic_bsz", "entropy_coeff", "calculate_entropy"})
    c[nb::str(key)] = attr(actor, key);
  c["train_batch_size"] = attr(attr(config, "data"), "train_batch_size");
  c["rollout_n"] = attr(attr(ref, "rollout"), "n");
  c["use_critic"] = attr(trainer, "use_critic");
  c["use_kl_in_reward"] = attr(algorithm, "use_kl_in_reward");
  c["use_kl_loss"] = attr(actor, "use_kl_loss");
  c["loss_agg_mode"] = attr(actor, "loss_agg_mode");
  auto scale = get(actor, "loss_scale_factor");
  c["loss_scale_factor"] = scale.is_none() ? nb::float_(0) : scale;
  c["rollout_correction_none"] = get(algorithm, "rollout_correction").is_none();
  c["loss_mode"] = attr(attr(actor, "policy_loss"), "loss_mode");
  c["distillation_enabled"] =
      import_function("verl.trainer.distillation",
                      "is_distillation_enabled")(get(config, "distillation"));
  c["router_replay"] = false;
  c["stochastic_forward"] = false;
  c["model_dense"] = true;
  c["custom_model"] = false;
  auto custom = get(attr(attr(attr(config, "trainer"), "v1"), "sampler"),
                    "custom_sampler");
  c["custom_sampler"] = !custom.is_none() && truthy(get(custom, "path")) &&
                        truthy(get(custom, "name"));
  c["parameter_sync_step"] = attr(trainer, "parameter_sync_step");
  c["actor_strategy"] = attr(actor, "strategy");
  auto model = attr(ref, "model");
  c["use_remove_padding"] = get(model, "use_remove_padding", nb::bool_(true));
  c["use_fused_kernels"] = get(model, "use_fused_kernels", nb::bool_(true));
  c["use_torch_compile"] = get(actor, "use_torch_compile", nb::bool_(true));
  nb::dict caps;
  for (const auto* key : {"trainer_hook", "worker_loss_hook",
                          "model_facts_verified", "batch_custody_supported"})
    caps[nb::str(key)] = true;
  nb::dict pins;
  for (const auto& pin : source_pins())
    pins[nb::str(pin.path.data(), pin.path.size())] =
        nb::str(pin.git_blob_sha1.data(), pin.git_blob_sha1.size());
  nb::dict facts;
  facts["schema"] = "akavion.verl-facts.v1";
  facts["framework"] = "verl_ppo";
  facts["source_commit"] = nb::str(kCommit.data(), kCommit.size());
  facts["source_verified"] = true;
  facts["source_blobs"] = pins;
  const auto detected_torch =
      text(module("torch").attr("__version__"), 64, false);
  facts["python_version"] = "3.12";
  facts["torch_version"] =
      detected_torch.starts_with("2.14.0") ? "2.14.0" : "2.11.0";
  facts["verl_version"] = "0.9.1";
  facts["mode"] = "optimize";
  facts["requested_strategy"] = requested_strategy;
  facts["on_unavailable"] = "refuse";
  facts["config"] = c;
  facts["capabilities"] = caps;
  return facts;
}
std::string trainer_snapshot(nb::handle trainer) {
  auto config = attr(trainer, "config");
  nb::dict snapshot;
  for (const auto* name : {"algorithm", "trainer", "data"})
    snapshot[nb::str(name)] = plain(attr(config, name));
  return canonical(snapshot);
}
void validate_packing_loss_config(nb::handle raw_actor) {
  require(!boolean(attr(raw_actor, "use_kl_loss")), "verl_packing_kl_loss");
  const auto mode = text(attr(raw_actor, "loss_agg_mode"), 64);
  require(mode == "token-mean" || mode == "token-sum" ||
              mode == "seq-mean-token-sum" || mode == "seq-mean-token-mean" ||
              mode == "seq-mean-token-sum-norm",
          "verl_packing_loss_denominator");
  if (mode == "seq-mean-token-sum-norm") {
    auto scale = attr(raw_actor, "loss_scale_factor");
    require(
        (PyFloat_CheckExact(scale.ptr()) || PyLong_CheckExact(scale.ptr())) &&
            nb::cast<double>(scale) > 0 &&
            std::isfinite(nb::cast<double>(scale)),
        "verl_packing_loss_denominator");
  }
}
void validate_trainer_startup(nb::handle trainer, const TrainerLease& state) {
  for (const auto* method :
       {"_step_once", "_compute_advantage", "_compute_ref_log_prob",
        "_balance_batch", "_get_required_batch_multiple",
        "_build_replay_buffer", "_resolve_filter_groups_metric",
        "_init_dataloader"}) {
    const auto qualified = std::string("PPOTrainer.") + method;
    loaded_function(attr(trainer, method),
                    FunctionIdentity{"verl.trainer.ppo.v1.trainer_base",
                                     qualified.c_str()});
  }
  require(text(attr(attr(attr(trainer, "config"), "trainer"), "v1")
                   .attr("trainer_mode"),
               64) == "sync",
          "verl_trainer_mode");
  require(text(attr(trainer, "trainer_mode"), 64) == "sync",
          "verl_trainer_mode");
  auto sync = get(attr(attr(attr(trainer, "config"), "trainer"), "v1"), "sync",
                  nb::dict());
  require(integer(get(sync, "parameter_sync_step", nb::int_(1))) == 1,
          "verl_parameter_sync");
  const auto expected_status =
      (state.requested_strategy == "composed_exact" ||
       state.requested_strategy == "configured_schedule")
          ? Status::Composed
          : Status::Reuse;
  require(admit(canonical(runtime_facts(trainer, state.requested_strategy)))
                  .status == expected_status,
          "verl_configuration");
  auto raw_actor =
      attr(attr(attr(trainer, "config"), "actor_rollout_ref"), "actor");
  if (state.toggles.uses_packing_hook())
    validate_packing_loss_config(raw_actor);
  const auto actor_strategy = text(attr(raw_actor, "strategy"), 64);
  if (actor_strategy == "megatron") {
    auto mcfg = get(raw_actor, "megatron", nb::dict());
    require(integer(get(mcfg, "pipeline_model_parallel_size", nb::int_(1)),
                    kMaxRanks) == 1,
            "verl_worker_topology");
    auto vpp = get(mcfg, "virtual_pipeline_model_parallel_size", nb::none());
    require(vpp.is_none() || integer(vpp, kMaxRanks) == 1,
            "verl_worker_topology");
    require(
        integer(get(mcfg, "context_parallel_size", nb::int_(1)), kMaxRanks) ==
                1 &&
            integer(get(mcfg, "expert_model_parallel_size", nb::int_(1)),
                    kMaxRanks) == 1 &&
            !boolean(get(mcfg, "dynamic_context_parallel", nb::bool_(false))) &&
            !boolean(get(mcfg, "use_megatron_fsdp", nb::bool_(false))) &&
            !boolean(get(get(mcfg, "override_ddp_config", nb::dict()),
                         "overlap_grad_reduce", nb::bool_(false))),
        "verl_worker_topology");
  }
  if (!state.trainer_config.empty())
    require(trainer_snapshot(trainer) == state.trainer_config,
            "verl_trainer_config");
  if (!state.config.empty())
    require(canonical(config_snapshot(attr(
                attr(trainer, "config"), "actor_rollout_ref"))) == state.config,
            "verl_trainer_config");
  if (state.group.is_valid())
    require(attr(trainer, "actor_rollout_wg").is(state.group),
            "verl_worker_group");
}
void trainer_unchanged(nb::handle trainer, const TrainerLease& state) {
  // Startup admits the source/model/configuration. Running code and structural
  // settings are fixed by contract; ordinary weights/scheduler state may
  // evolve. Only execution ownership is checked here.
  require(attr(trainer, "actor_rollout_wg").is(state.group),
          "verl_worker_group");
}
void release_group(TrainerLease& state) {
  if (!state.group.is_valid() || state.id.empty()) return;
  auto values = state.group.attr("akavion_release")(state.id);
  require(PyList_CheckExact(values.ptr()) && nb::len(values) == state.world,
          "verl_release_reports");
  std::vector<bool> seen(static_cast<std::size_t>(state.world));
  for (auto report : nb::borrow<nb::list>(values)) {
    require(
        PyDict_CheckExact(report.ptr()) &&
            nb::len(report) == (state.toggles.uses_packing_hook() ? 7 : 6) &&
            text(item(report, "lease_id"), 64) == state.id &&
            boolean(item(report, "released")),
        "verl_release_reports");
    auto rank = integer(item(report, "rank"), kMaxRanks);
    require(rank < state.world && !seen[static_cast<std::size_t>(rank)],
            "verl_release_reports");
    seen[static_cast<std::size_t>(rank)] = true;
    retain_worker_metrics(report, rank, state);
  }
  state.ready = false;
}
nb::dict runtime_status(const TrainerLease& state) {
  nb::dict result;
  result["schema"] = "akavion.verl-runtime.v1";
  result["verification_policy"] = "startup_only_v2";
  nb::list worker_metrics;
  for (const auto& metrics : state.worker_metrics) {
    nb::dict row;
    row["model_sha256"] = metrics.model;
    row["verify_worker_ns"] = metrics.verify_ns;
    row["verify_worker_calls"] = metrics.verify_calls;
    row["dp_rank"] = metrics.dp_rank;
    row["tp_rank"] = metrics.tp_rank;
    if (state.toggles.uses_packing_hook())
      row["packing_counts"] = packing_counts(metrics.packing);
    worker_metrics.append(row);
  }
  result["worker_metrics"] = worker_metrics;
  nb::dict sync_counts;
  sync_counts["initial_syncs_elided"] = state.weight_sync.initial_syncs_elided;
  sync_counts["stationary_sync_skips"] =
      state.weight_sync.stationary_sync_skips;
  sync_counts["executed_syncs"] = state.weight_sync.executed_syncs;
  result["weight_sync_counts"] = sync_counts;
  result["rows_per_update"] = state.rows;
  result["horizon_steps"] = state.horizon;
  result["optimized_updates"] = state.optimized_updates;
  result["baseline_forwards"] = state.baseline_forwards;
  result["skipped_forwards"] = state.skipped_forwards;
  result["pending_generation"] = state.pending;
  result["released"] = state.released;
  result["poisoned"] = state.poisoned;
  const char* active_strategy =
      state.requested_strategy == "configured_schedule" ? "configured_schedule"
      : state.composed                                  ? "composed_exact"
                                                        : "old_logprob_reuse";
  const bool any_executed =
      state.skipped_forwards != 0 || state.optimized_updates != 0;
  const bool mixed_run = (state.toggles.rescore_fusion && any_executed &&
                          state.baseline_forwards != 0) ||
                         (state.baseline && any_executed);
  result["strategy"] =
      mixed_run ? "mixed"
      : (any_executed || (state.ready && !state.baseline && !state.observe))
          ? active_strategy
          : "baseline";
  result["status"] =
      state.poisoned   ? "poisoned"
      : state.released ? (mixed_run ? "released_mixed" : "released")
      : state.pending  ? "optimized_pending"
      : state.baseline ? (state.optimized_updates != 0 ? "mixed" : "baseline")
      : state.observe  ? "observe"
      : state.ready    ? "worker_hooks_ready"
                       : "configuration_pending_worker_custody";
  result["reason"] = state.reason;
  result["evidence"] = "local_process_custody_not_attestation";
  result["trainer_mode"] = state.mode;
  result["removed_metrics"] =
      nb::make_tuple("actor/entropy", "rollout_debug_metrics");
  return result;
}
template <typename Function>
auto safe(Function&& function) {
  try {
    return function();
  } catch (const Failure& failure) {
    PyErr_Clear();
    throw nb::value_error(failure.reason);
  } catch (const nb::python_error&) {
    // Preserve the customer's upstream exception type/value/traceback. Native
    // policy Failure and unexpected C++ exceptions retain fixed diagnostics.
    throw;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (...) {
    PyErr_Clear();
    throw nb::value_error("verl_native_failure");
  }
}
}  // namespace
namespace {
nb::object owned_config(nb::handle value, unsigned depth = 0) {
  require(depth < 24, "verl_snapshot_limit");
  auto dataclasses = module("dataclasses");
  if (nb::cast<bool>(dataclasses.attr("is_dataclass")(value))) {
    nb::dict result;
    for (auto field :
         nb::borrow<nb::iterable>(dataclasses.attr("fields")(value))) {
      const auto name = text(attr(field, "name"), 256);
      if (name == "model_config" || name == "global_batch_info") continue;
      result[nb::str(name.c_str())] =
          owned_config(attr(value, name.c_str()), depth + 1);
    }
    return result;
  }
  auto converted = plain(value);
  if (PyDict_CheckExact(converted.ptr())) {
    nb::dict result;
    for (auto [key, child] : nb::borrow<nb::dict>(converted))
      result[key] = owned_config(child, depth + 1);
    return result;
  }
  if (PyList_CheckExact(converted.ptr()) ||
      PyTuple_CheckExact(converted.ptr())) {
    nb::list result;
    for (auto child : nb::borrow<nb::iterable>(converted))
      result.append(owned_config(child, depth + 1));
    return result;
  }
  return converted;
}
struct RealizedConfigInput {
  nb::handle worker;
  nb::handle original_loss;
};
std::string realized_config(RealizedConfigInput input) {
  const auto worker = input.worker;
  const auto original_loss = input.original_loss;
  auto config = item(attr(original_loss, "keywords"), "config");
  auto engine = attr(attr(worker, "actor"), "engine");
  require(attr(config, "model_config").is(attr(engine, "model_config")),
          "verl_worker_config");
  nb::dict snapshot;
  snapshot["loss"] = owned_config(config);
  snapshot["engine"] = owned_config(attr(engine, "engine_config"));
  snapshot["optimizer"] = owned_config(attr(engine, "optimizer_config"));
  return canonical(snapshot);
}
std::string environment(const char* key, const char* fallback) {
  return text(module("os").attr("environ").attr("get")(key, fallback), 64);
}
bool env_flag(const char* key, bool fallback) {
  auto environ = module("os").attr("environ");
  if (!nb::cast<bool>(environ.attr("__contains__")(key))) return fallback;
  const auto val = text(environ[nb::str(key)], 16);
  if (val == "1") return true;
  if (val == "0") return false;
  throw Failure{"verl_strategy"};
}
ScheduleToggles parse_toggles(std::string_view strategy) {
  if (strategy == "baseline") return {};
  if (strategy == "old_logprob_reuse") {
    return {
        .rescore_fusion = true,
        .row_packing = false,
        .witness_elision = false,
        .fast_weight_sync = false,
    };
  }
  if (strategy == "composed_exact") {
    return {
        .rescore_fusion = true,
        .row_packing = true,
        .witness_elision = false,
        .fast_weight_sync = false,
    };
  }
  if (strategy == "configured_schedule") {
    return {
        .rescore_fusion = env_flag("AKAVION_RESCORE_FUSION", false),
        .row_packing = env_flag("AKAVION_ROW_PACKING", false),
        .witness_elision = env_flag("AKAVION_WITNESS_ELISION", false),
        .fast_weight_sync = env_flag("AKAVION_FAST_WEIGHT_SYNC", false),
    };
  }
  throw Failure{"verl_strategy"};
}
struct WorkerPrepareInput {
  nb::handle worker;
  nb::handle contract;
};
nb::object prepare_worker(WorkerPrepareInput input) {
  const auto worker = input.worker;
  const auto contract = input.contract;
  const auto selected = environment("AKAVION_STRATEGY", "baseline");
  const bool composed = selected == "composed_exact";
  const bool configured = selected == "configured_schedule";
  const std::size_t expected_len = configured ? 10 : composed ? 6 : 5;
  require(
      PyDict_CheckExact(contract.ptr()) && nb::len(contract) == expected_len,
      "verl_worker_contract");
  require(
      text(item(contract, "schema"), 64) == "akavion.verl-worker-contract.v1",
      "verl_worker_contract");
  const auto id = text(item(contract, "lease_id"), 64);
  const bool observing = boolean(item(contract, "observe"));
  require((selected == "old_logprob_reuse" || composed || configured) &&
              environment("AKAVION_MODE", "baseline") ==
                  (observing ? "observe" : "optimize"),
          "verl_worker_mode_unavailable");
  const auto toggles = parse_toggles(selected);
  require(toggles.any(), "verl_worker_mode_unavailable");
  if (composed)
    require(text(item(contract, "strategy"), 64) == "composed_exact",
            "verl_worker_contract");
  if (configured) {
    require(text(item(contract, "strategy"), 64) == "configured_schedule" &&
                boolean(item(contract, "rescore_fusion")) ==
                    toggles.rescore_fusion &&
                boolean(item(contract, "row_packing")) == toggles.row_packing &&
                boolean(item(contract, "witness_elision")) ==
                    toggles.witness_elision &&
                boolean(item(contract, "fast_weight_sync")) ==
                    toggles.fast_weight_sync,
            "verl_worker_contract");
  }
  require(
      id.size() == 32 && std::ranges::all_of(id,
                                             [](char c) {
                                               return (c >= '0' && c <= '9') ||
                                                      (c >= 'a' && c <= 'f');
                                             }),
      "verl_worker_contract");
  require(!leases().contains(nb::str(worker_key(worker, id).c_str())) &&
              nb::len(leases()) < 64,
          "verl_worker_lease");
  auto raw_actor = attr(attr(worker, "config"), "actor");
  const auto actor_strategy = text(attr(raw_actor, "strategy"), 64);
  require(actor_strategy == "fsdp" || actor_strategy == "megatron",
          "verl_worker_engine");
  const bool is_megatron = actor_strategy == "megatron";
  pinned_sources(is_megatron);
  stack();
  require(nb::cast<bool>(module("builtins")
                             .attr("isinstance")(
                                 worker, module("verl.workers.engine_workers")
                                             .attr("ActorRolloutRefWorker"))),
          "verl_worker_type");
  require(boolean(attr(worker, "_is_actor")), "verl_worker_type");
  const auto snapshot = canonical(config_snapshot(attr(worker, "config")));
  require(snapshot == text(item(contract, "config")), "verl_worker_config");
  auto actor = attr(worker, "actor");
  auto original = attr(actor, "loss_fn");
  require(
      nb::cast<bool>(module("builtins")
                         .attr("isinstance")(
                             original, module("functools").attr("partial"))),
      "verl_worker_loss");
  require(attr(original, "func")
              .is(module("verl.workers.utils.losses").attr("ppo_loss")),
          "verl_worker_loss");
  auto loss_config = item(attr(original, "keywords"), "config");
  auto expected_cfg_type =
      module("verl.workers.config")
          .attr(is_megatron ? "McoreActorConfig" : "FSDPActorConfig");
  require(module("builtins").attr("type")(loss_config).is(expected_cfg_type),
          "verl_worker_config");
  if (toggles.uses_packing_hook()) validate_packing_loss_config(raw_actor);
  for (const auto* key :
       {"ppo_epochs", "ppo_mini_batch_size", "ppo_micro_batch_size_per_gpu",
        "entropy_coeff", "calculate_entropy", "calculate_sum_pi_squared",
        "loss_agg_mode", "use_kl_loss", "kl_loss_coef", "kl_loss_type",
        "clip_ratio", "clip_ratio_low", "clip_ratio_high", "clip_ratio_c",
        "use_dynamic_bsz", "loss_scale_factor"})
    require(canonical(get(loss_config, key)) == canonical(get(raw_actor, key)),
            "verl_worker_config");
  auto state = std::make_unique<WorkerLease>();
  state->id = id;
  state->key = worker_key(worker, id);
  state->config = snapshot;
  state->requested_strategy = selected;
  state->actor_strategy = actor_strategy;
  state->toggles = toggles;
  state->worker_ref = module("weakref").attr("ref")(worker);
  state->engine = attr(actor, "engine");
  state->original_loss = original;
  state->composed = composed;
  state->model = model_snapshot(worker, actor_strategy);
  state->rank = integer(attr(worker, "rank"), kMaxRanks);
  state->world = integer(attr(worker, "world_size"), kMaxRanks);
  state->dp =
      integer(state->engine.attr("get_data_parallel_size")(), kMaxRanks);
  state->dp_rank =
      integer(state->engine.attr("get_data_parallel_rank")(), kMaxRanks);
  auto engine_config = attr(actor, "engine_config");
  require(text(attr(engine_config, "strategy"), 64) == actor_strategy,
          "verl_worker_engine");
  if (is_megatron) {
    require(
        !boolean(
            get(engine_config, "dynamic_context_parallel", nb::bool_(false))) &&
            integer(
                get(engine_config, "pipeline_model_parallel_size", nb::int_(1)),
                kMaxRanks) == 1 &&
            integer(get(engine_config, "context_parallel_size", nb::int_(1)),
                    kMaxRanks) == 1 &&
            integer(
                get(engine_config, "expert_model_parallel_size", nb::int_(1)),
                kMaxRanks) == 1 &&
            !boolean(
                get(engine_config, "use_megatron_fsdp", nb::bool_(false))) &&
            !boolean(get(engine_config, "use_dist_checkpointing",
                         nb::bool_(false))) &&
            !boolean(get(get(engine_config, "override_ddp_config", nb::dict()),
                         "overlap_grad_reduce", nb::bool_(false))) &&
            (!toggles.uses_packing_hook() ||
             !boolean(get(
                 get(engine_config, "override_transformer_config", nb::dict()),
                 "calculate_per_token_loss", nb::bool_(false)))) &&
            boolean(get(engine_config, "use_mbridge", nb::bool_(true))),
        "verl_worker_topology");
    auto dist_ckpt_path =
        get(engine_config, "dist_checkpointing_path", nb::none());
    require(dist_ckpt_path.is_none() || text(dist_ckpt_path, 4096).empty(),
            "verl_worker_topology");
    auto vpp =
        get(engine_config, "virtual_pipeline_model_parallel_size", nb::none());
    require(vpp.is_none() || integer(vpp, kMaxRanks) == 1,
            "verl_worker_topology");
    auto mpu = module("megatron.core.parallel_state");
    state->tp =
        integer(mpu.attr("get_tensor_model_parallel_world_size")(), kMaxRanks);
    state->tp_rank =
        integer(mpu.attr("get_tensor_model_parallel_rank")(), kMaxRanks);
    require(state->tp == integer(get(engine_config,
                                     "tensor_model_parallel_size", nb::int_(1)),
                                 kMaxRanks) &&
                integer(mpu.attr("get_pipeline_model_parallel_world_size")(),
                        kMaxRanks) == 1 &&
                integer(mpu.attr("get_context_parallel_world_size")(),
                        kMaxRanks) == 1 &&
                state->dp > 0 && state->tp > 0 &&
                state->world == state->dp * state->tp &&
                state->dp_rank < state->dp && state->tp_rank < state->tp &&
                state->rank < state->world,
            "verl_worker_topology");
  } else {
    state->tp = 1;
    state->tp_rank = 0;
    require(state->dp > 0 && state->dp == state->world &&
                state->dp_rank == state->rank && state->rank < state->world,
            "verl_worker_topology");
  }
  state->observe = boolean(item(contract, "observe"));
  require(integer(item(contract, "world_size"), kMaxRanks) == state->world,
          "verl_worker_topology");
  if (state->toggles.uses_packing_hook() && !state->observe) {
    require(state->dp == 1, "verl_packing_capability");
    state->original_batch = state->engine.attr("forward_backward_batch");
    if (is_megatron) {
      require(nb::len(attr(state->engine, "module")) == 1,
              "verl_packing_capability");
      loaded_function(
          state->original_batch,
          FunctionIdentity{"verl.workers.engine.megatron.transformer_impl",
                           "MegatronEngine.forward_backward_batch"});
    } else {
      require(state->engine.attr("scaler").is_none() &&
                  boolean(attr(engine_config, "use_orig_params")),
              "verl_packing_capability");
      loaded_function(
          state->original_batch,
          FunctionIdentity{"verl.workers.engine.fsdp.transformer_impl",
                           "FSDPEngine.forward_backward_batch"});
    }
    state->participating = nb::none();
    loaded_function(
        module("akavion_verl_bridge").attr("forward_backward"),
        FunctionIdentity{"akavion_verl_bridge", "forward_backward"});
    auto bridge = module("akavion_verl_bridge");
    for (const auto* name :
         {"execute_packing", "execute_megatron_packing", "advantage_facts"})
      loaded_function(bridge.attr(name),
                      FunctionIdentity{"akavion_verl_bridge", name});
    state->packing_call = object(bridge.attr(
        is_megatron ? "execute_megatron_packing" : "execute_packing"));
    state->advantage_call = object(bridge.attr("advantage_facts"));
    state->packing_replacement =
        module("functools")
            .attr("partial")(
                module("akavion_verl_bridge").attr("forward_backward"),
                nb::arg("lease_id") = state->key);
  }
  for (const auto* flag :
       {"use_dynamic_bsz", "use_remove_padding", "use_fused_kernels"})
    require(!boolean(attr(engine_config, flag)), "verl_worker_engine");
  require(!boolean(get(engine_config, "use_torch_compile", nb::bool_(false))) &&
              !boolean(get(raw_actor, "use_torch_compile", nb::bool_(false))),
          "verl_worker_engine");
  require(integer(attr(engine_config, "infer_micro_batch_size_per_gpu")) > 0 &&
              integer(attr(engine_config, "infer_micro_batch_size_per_gpu")) ==
                  integer(attr(engine_config, "micro_batch_size_per_gpu")),
          "verl_worker_microbatch");
  // Copy the complete realized loss/engine/optimizer configuration separately
  // from the raw cross-process projection. Upstream global_batch_info is the
  // only intentionally mutable loss field, populated by ppo_loss itself.
  state->realized = realized_config(RealizedConfigInput{worker, original});
  state->replacement =
      module("functools")
          .attr("partial")(module("akavion_verl_bridge").attr("loss"),
                           nb::arg("lease_id") = state->key);
  auto result = report(*state);
  auto bound = nb::cast(state.get(), nb::rv_policy::take_ownership);
  auto* transferred = state.release();
  require(transferred == nb::cast<WorkerLease*>(bound),
          "verl_native_ownership");
  const auto key = nb::cast<WorkerLease&>(bound).key;
  leases()[nb::str(key.c_str())] = bound;
  auto& installing = nb::cast<WorkerLease&>(bound);
  LeaseUse use(bound, installing);
  nb::setattr(worker, "_akavion_worker_state", bound);
  try {
    if (installing.toggles.uses_packing_hook() && !installing.observe)
      nb::setattr(installing.engine, "forward_backward_batch",
                  installing.packing_replacement);
    attr(worker, "set_loss_fn")(nb::cast<WorkerLease&>(bound).replacement);
    worker_unchanged(worker, nb::cast<WorkerLease&>(bound));
  } catch (...) {
    const auto cause = std::current_exception();
    installing.poisoned = true;
    installing.armed = false;
    try {
      restore_batch(installing);
      attr(actor, "set_loss_fn")(original);
      require(attr(actor, "loss_fn").is(original), "verl_restore_loss_failed");
      leases().attr("pop")(key, nb::none());
      installing.released = true;
    } catch (...) {
      // Retain the poisoned strong owner for a later explicit cleanup attempt.
      if (control_exception(cause)) std::rethrow_exception(cause);
      throw;
    }
    std::rethrow_exception(cause);
  }
  return result;
}
void verify_worker(nb::handle worker, WorkerLease& state) {
  struct Timing {
    WorkerLease& state;
    std::chrono::steady_clock::time_point start{
        std::chrono::steady_clock::now()};
    ~Timing() {
      const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count();
      if (elapsed >= 0) {
        const auto ns = static_cast<std::uint64_t>(elapsed);
        state.verify_ns =
            ns > std::numeric_limits<std::uint64_t>::max() - state.verify_ns
                ? std::numeric_limits<std::uint64_t>::max()
                : state.verify_ns + ns;
      }
      if (state.verify_calls < std::numeric_limits<std::uint64_t>::max())
        ++state.verify_calls;
    }
  } timing{state};
  // Full source/model/config validation belongs to prepare_worker. Retain
  // inexpensive checks for our installed objects and live execution protocol.
  require(state.worker_ref().is(worker), "verl_worker_owner");
  auto actor = attr(worker, "actor");
  require(attr(actor, "engine").is(state.engine), "verl_worker_engine");
  require(attr(actor, "loss_fn").is(state.replacement), "verl_worker_loss");
  if (state.toggles.uses_packing_hook() && !state.observe)
    require(attr(state.engine, "forward_backward_batch")
                .is(state.packing_replacement),
            "verl_worker_engine");
}
nb::object release_worker(nb::handle worker, const std::string& id) {
  auto registry = leases();
  const auto key = worker_key(worker, id);
  nb::object owner;
  if (registry.contains(nb::str(key.c_str())))
    owner = object(registry[nb::str(key.c_str())]);
  else if (nb::hasattr(worker, "_akavion_worker_state"))
    owner = attr(worker, "_akavion_worker_state");
  else
    throw Failure{"verl_cleanup_unknown_owner"};
  auto& state = nb::cast<WorkerLease&>(owner);
  LeaseUse use(owner, state, false, true);
  require(state.key == key && state.worker_ref().is(worker) && !state.active &&
              !state.loss_busy && !state.engine_busy,
          "verl_worker_owner");
  if (!state.released) {
    auto actor = attr(worker, "actor");
    try {
      require(attr(actor, "loss_fn").is(state.replacement) ||
                  attr(actor, "loss_fn").is(state.original_loss),
              "verl_restore_loss_failed");
      if (attr(actor, "loss_fn").is(state.replacement))
        attr(actor, "set_loss_fn")(state.original_loss);
      require(attr(actor, "loss_fn").is(state.original_loss),
              "verl_restore_loss_failed");
      restore_batch(state);
      registry.attr("pop")(key, nb::none());
      state.armed = false;
      state.released = true;
    } catch (...) {
      state.poisoned = true;
      state.armed = false;
      throw;
    }
  }
  nb::dict acknowledgment;
  acknowledgment["lease_id"] = id;
  acknowledgment["rank"] = state.rank;
  acknowledgment["released"] = true;
  acknowledgment["model_sha256"] = state.model;
  acknowledgment["verify_worker_ns"] = state.verify_ns;
  acknowledgment["verify_worker_calls"] = state.verify_calls;
  if (state.toggles.uses_packing_hook())
    acknowledgment["packing_counts"] = packing_counts(state.packing);
  return acknowledgment;
}
nb::object initialize_trainer(nb::handle trainer) {
  auto owner = trainer_owner(trainer);
  auto& state = nb::cast<TrainerLease&>(owner);
  LeaseUse use(owner, state);
  if (state.baseline) return runtime_status(state);
  try {
    const auto actor_strategy = text(
        attr(attr(attr(attr(trainer, "config"), "actor_rollout_ref"), "actor"),
             "strategy"),
        64);
    const bool is_megatron = actor_strategy == "megatron";
    state.actor_strategy = actor_strategy;
    pinned_sources(is_megatron);
    stack();
    validate_trainer_startup(trainer, state);
    state.config = canonical(
        config_snapshot(attr(attr(trainer, "config"), "actor_rollout_ref")));
    state.trainer_config = trainer_snapshot(trainer);
    state.group = attr(trainer, "actor_rollout_wg");
    state.world = integer(state.group.attr("world_size"), kMaxRanks);
    require(state.world > 0, "verl_worker_topology");
    if (state.toggles.uses_packing_hook() && !state.observe && !is_megatron)
      require(state.world == 1, "verl_packing_capability");
    if (!state.toggles.row_packing && state.toggles.witness_elision &&
        !state.observe) {
      const auto micro = integer(
          attr(
              attr(attr(attr(trainer, "config"), "actor_rollout_ref"), "actor"),
              "ppo_micro_batch_size_per_gpu"),
          2147483647ULL);
      require(micro > 0 && state.rows % micro == 0, "verl_packing_capability");
    }
    if (state.toggles.uses_packing_hook() ||
        state.requested_strategy == "configured_schedule") {
      state.horizon = integer(attr(trainer, "total_training_steps"), 10000000);
      require(state.horizon > 0, "verl_packing_capability");
    }
    state.id = text(module("secrets").attr("token_hex")(16), 32);
    nb::dict contract;
    contract["schema"] = "akavion.verl-worker-contract.v1";
    contract["lease_id"] = state.id;
    contract["config"] = state.config;
    contract["observe"] = state.observe;
    contract["world_size"] = state.world;
    if (state.composed) {
      contract["strategy"] = "composed_exact";
    } else if (state.requested_strategy == "configured_schedule") {
      contract["strategy"] = "configured_schedule";
      contract["rescore_fusion"] = state.toggles.rescore_fusion;
      contract["row_packing"] = state.toggles.row_packing;
      contract["witness_elision"] = state.toggles.witness_elision;
      contract["fast_weight_sync"] = state.toggles.fast_weight_sync;
    }
    reports(state.group.attr("akavion_prepare")(contract), state);
    trainer_owned(trainer, owner);
    state.ready = true;
    return runtime_status(state);
  } catch (...) {
    // All prepared workers must be restored before returning a Baseline.
    // A failed release refuses; it never silently claims fallback succeeded.
    const auto cause = std::current_exception();
    const bool control = control_exception(cause);
    if (control) state.poisoned = true;
    PyErr_Clear();
    try {
      release_group(state);
    } catch (...) {
      state.poisoned = true;
      if (control) std::rethrow_exception(cause);
      attach_python_cause(FailureChain{cause, std::current_exception()});
      throw;
    }
    if (control || !state.fallback) std::rethrow_exception(cause);
    PyErr_Clear();
    state.baseline = true;
    state.reason = "verl_worker_custody_unavailable";
    return runtime_status(state);
  }
}
struct OldLogInput {
  nb::handle trainer;
  nb::handle batch;
  nb::handle metrics;
  nb::handle baseline;
};
nb::object old_log_prob(OldLogInput input) {
  const auto trainer = input.trainer;
  const auto batch = input.batch;
  const auto metrics = input.metrics;
  const auto baseline = input.baseline;
  auto owner = trainer_owner(trainer);
  auto& state = nb::cast<TrainerLease&>(owner);
  LeaseUse use(owner, state);
  require(attr(baseline, "__self__").is(trainer), "verl_trainer_owner");
  const auto warmup = integer(get(attr(attr(trainer, "config"), "trainer"),
                                  "critic_warmup", nb::int_(0)));
  const auto step = integer(attr(trainer, "global_steps"));
  if (state.baseline || state.observe || step < warmup ||
      (!state.toggles.rescore_fusion && !state.toggles.uses_packing_hook())) {
    auto result = object(baseline)(batch, metrics);
    trainer_owned(trainer, owner);
    ++state.baseline_forwards;
    return result;
  }
  require(state.ready && !state.pending, "verl_batch_sequence");
  require(get(attr(batch, "extra_info"), kMarker).is_none(),
          "verl_batch_marker");
  try {
    trainer_unchanged(trainer, state);
    auto config = attr(trainer, "config");
    const auto mini =
        integer(attr(attr(attr(config, "actor_rollout_ref"), "actor"),
                     "ppo_mini_batch_size"));
    const auto n = integer(
        attr(attr(attr(config, "actor_rollout_ref"), "rollout"), "n"), 65536);
    require(mini > 0 && n > 0 &&
                mini <= std::numeric_limits<std::uint64_t>::max() / n,
            "verl_batch_geometry");
    state.rows = mini * n;
    if (state.toggles.uses_packing_hook())
      require(state.rows <= 65536, "verl_packing_geometry");
    state.batch_keys = canonical(attr(batch, "keys"));
    state.batch_partition = canonical(attr(batch, "partition_id"));
    state.batch_step = step;
    require(state.rows == nb::len(batch) && state.dp > 0 &&
                state.rows % state.dp == 0,
            "verl_batch_geometry");
    require(state.generation < 2147483647, "verl_batch_sequence");
    if (state.toggles.rescore_fusion) {
      ++state.generation;
      reports(state.group.attr("akavion_arm")(state.id, state.generation,
                                              state.rows),
              state);
    }
  } catch (...) {
    const auto cause = std::current_exception();
    const bool control = control_exception(cause);
    if (control) state.poisoned = true;
    PyErr_Clear();
    try {
      release_group(state);
    } catch (...) {
      state.poisoned = true;
      if (control) std::rethrow_exception(cause);
      attach_python_cause(FailureChain{cause, std::current_exception()});
      throw;
    }
    if (control || !state.fallback) std::rethrow_exception(cause);
    PyErr_Clear();
    state.baseline = true;
    state.reason = "verl_batch_custody_unavailable";
    auto result = object(baseline)(batch, metrics);
    trainer_owned(trainer, owner);
    ++state.baseline_forwards;
    return result;
  }
  // Everything that can choose Baseline ran before this write. Subsequent
  // failures are fail-stop and cannot invoke the optimized loss on a sentinel.
  trainer_owned(trainer, owner);
  if (!state.toggles.rescore_fusion) {
    // Run the unfused old-logprob forward BEFORE arming workers so worker
    // engine_batch(forward_only=True) executes with !state.armed.
    nb::object output;
    try {
      output = object(baseline)(batch, metrics);
      trainer_owned(trainer, owner);
      require(
          canonical(attr(output, "keys")) == state.batch_keys &&
              canonical(attr(output, "partition_id")) == state.batch_partition,
          "verl_batch_identity");
      ++state.generation;
      reports(state.group.attr("akavion_arm")(state.id, state.generation,
                                              state.rows),
              state);
    } catch (...) {
      const auto cause = std::current_exception();
      const bool control = control_exception(cause);
      state.poisoned = true;
      PyErr_Clear();
      try {
        release_group(state);
      } catch (...) {
        if (control) std::rethrow_exception(cause);
        attach_python_cause(FailureChain{cause, std::current_exception()});
        throw;
      }
      std::rethrow_exception(cause);
    }
    trainer_owned(trainer, owner);
    ++state.baseline_forwards;
    state.pending = true;
    nb::dict marker;
    marker["lease_id"] = state.id;
    marker["generation"] = state.generation;
    marker["fused"] = false;
    attr(output, "extra_info")[nb::str(kMarker)] = marker;
    return output;
  }
  state.pending = true;
  ++state.skipped_forwards;
  auto tq = module("transfer_queue");
  nb::list selected_fields;
  selected_fields.append("response_mask");
  auto data = tq.attr("kv_batch_get")(
      nb::arg("keys") = attr(batch, "keys"),
      nb::arg("partition_id") = attr(batch, "partition_id"),
      nb::arg("select_fields") = selected_fields);
  auto mask = item(data, "response_mask");
  require(nb::cast<bool>(
              module("builtins")
                  .attr("isinstance")(mask, module("torch").attr("Tensor"))) &&
              boolean(attr(mask, "is_nested")),
          "verl_response_shape");
  data[nb::str("old_log_probs")] = module("torch").attr("full_like")(
      mask, module("math").attr("nan"),
      nb::arg("dtype") = module("torch").attr("float32"));
  // Store only the sentinel. The original response mask and other customer
  // tensors remain owned by TransferQueue and are never written back here.
  auto output = tq.attr("kv_batch_put")(
      nb::arg("keys") = attr(batch, "keys"),
      nb::arg("partition_id") = attr(batch, "partition_id"),
      nb::arg("fields") = data.attr("select")("old_log_probs"));
  trainer_owned(trainer, owner);
  require(canonical(attr(output, "keys")) == state.batch_keys &&
              canonical(attr(output, "partition_id")) == state.batch_partition,
          "verl_batch_identity");
  attr(output, "extra_info").attr("update")(attr(batch, "extra_info"));
  nb::dict marker;
  marker["lease_id"] = state.id;
  marker["generation"] = state.generation;
  if (state.requested_strategy == "configured_schedule") marker["fused"] = true;
  attr(output, "extra_info")[nb::str(kMarker)] = marker;
  return output;
}
nb::object engine_batch(nb::handle data, nb::handle loss_function,
                        bool forward_only, const std::string& id) {
  auto owner = lease_owner(id);
  auto& state = nb::cast<WorkerLease&>(owner);
  require(state.toggles.uses_packing_hook() && !state.observe &&
              !state.poisoned && !state.released,
          "verl_packing_capability");
  worker_owned(state, owner);
  if (forward_only) {
    require(!state.active && !state.armed, "verl_packing_sequence");
    LeaseUse use(owner, state);
    auto result = state.original_batch(data, loss_function,
                                       nb::arg("forward_only") = true);
    worker_owned(state, owner);
    return result;
  }
  struct EngineUse {
    nb::object owner;
    WorkerLease& state;
    int exceptions{std::uncaught_exceptions()};
    EngineUse(nb::object held, WorkerLease& lease)
        : owner(std::move(held)), state(lease) {
      require(state.busy && state.active && state.armed && !state.loss_busy &&
                  !state.engine_busy &&
                  state.thread == std::this_thread::get_id(),
              "verl_packing_sequence");
      state.engine_busy = true;
    }
    ~EngineUse() {
      state.engine_busy = false;
      if (std::uncaught_exceptions() > exceptions) state.poisoned = true;
    }
    EngineUse(const EngineUse&) = delete;
    EngineUse& operator=(const EngineUse&) = delete;
  } use(owner, state);
  require(state.generation > 0 &&
              state.packing_updates == state.generation - 1 &&
              loss_function.is(state.replacement),
          "verl_packing_sequence");
  auto worker = state.worker_ref();
  require(!worker.is_none(), "verl_worker_owner");
  verify_worker(worker, state);
  auto tu = module("verl.utils.tensordict_utils");
  require(
      nb::len(data) == state.rows && state.rows <= 65536 &&
          integer(tu.attr("get")(data, "global_batch_size")) == state.rows &&
          !boolean(tu.attr("get")(data, "return_model_output", false)),
      "verl_packing_geometry");
  const auto micro =
      integer(tu.attr("get")(data, "micro_batch_size_per_gpu"), 65536);
  require(
      micro > 0 && micro == integer(attr(attr(state.engine, "engine_config"),
                                         "micro_batch_size_per_gpu")),
      "verl_packing_geometry");
  auto advantages = item(data, "advantages");
  auto tensors = advantages.attr("unbind")();
  require(nb::len(tensors) == state.rows, "verl_packing_geometry");
  for (auto tensor : nb::borrow<nb::iterable>(tensors))
    require(integer(tensor.attr("numel")()) > 0, "verl_packing_advantages");
  auto facts = state.advantage_call(tensors);
  require(PyList_CheckExact(facts.ptr()) && nb::len(facts) == state.rows,
          "verl_packing_advantages");
  std::vector<std::uint8_t> zeros;
  zeros.reserve(static_cast<std::size_t>(state.rows));
  for (auto row : nb::borrow<nb::iterable>(facts)) {
    require(
        PyList_CheckExact(row.ptr()) && nb::len(row) == 2 && boolean(row[0]),
        "verl_packing_advantages");
    zeros.push_back(boolean(row[1]) ? 1 : 0);
  }
  PackingPlan resolved_plan;
  if (state.toggles.row_packing) {
    auto plan = packing_plan(zeros, static_cast<std::size_t>(micro),
                             state.packing_updates == 0);
    require(plan.has_value(), "verl_packing_geometry");
    resolved_plan = std::move(*plan);
  } else {
    // Witness elision without row repacking: keep original unpacked
    // microbatch boundaries and elide only microbatches whose rows are all
    // exact-zero advantage.
    const auto mb = static_cast<std::size_t>(micro);
    require(!zeros.empty() && mb > 0 && zeros.size() % mb == 0,
            "verl_packing_geometry");
    if (state.packing_updates == 0) {
      resolved_plan.packed = false;
      for (std::size_t offset = 0; offset < zeros.size(); offset += mb) {
        std::vector<std::size_t> chunk;
        chunk.reserve(mb);
        for (std::size_t i = 0; i < mb; ++i) chunk.push_back(offset + i);
        resolved_plan.gradient.push_back(std::move(chunk));
      }
    } else {
      for (std::size_t offset = 0; offset < zeros.size(); offset += mb) {
        bool all_zero = true;
        std::vector<std::size_t> chunk;
        chunk.reserve(mb);
        for (std::size_t i = 0; i < mb; ++i) {
          chunk.push_back(offset + i);
          if (zeros[offset + i] == 0) all_zero = false;
        }
        if (all_zero)
          resolved_plan.witness.push_back(std::move(chunk));
        else
          resolved_plan.gradient.push_back(std::move(chunk));
      }
      resolved_plan.packed = !resolved_plan.witness.empty();
    }
  }
  auto encode = [](const auto& batches) {
    nb::list output;
    for (const auto& batch : batches) {
      nb::list rows;
      for (auto row : batch) rows.append(row);
      output.append(rows);
    }
    return output;
  };
  nb::dict selected;
  selected["packed"] = resolved_plan.packed;
  selected["gradient"] = encode(resolved_plan.gradient);
  selected["witness"] = encode(resolved_plan.witness);
  require(state.packing[0] < std::numeric_limits<std::uint64_t>::max(),
          "verl_packing_counter");
  const auto candidate = state.packing[0] + 1;
  const bool probe =
      resolved_plan.packed && (candidate <= 8 || candidate % 32 == 0);
  auto result = state.packing_call(
      state.engine, state.original_batch, data, loss_function, selected,
      state.participating, probe,
      nb::arg("elide_witness") = state.toggles.witness_elision,
      nb::arg("fused_old_log_probs") = state.toggles.rescore_fusion);
  worker_owned(state, owner);
  require(PyDict_CheckExact(result.ptr()) && nb::len(result) == 3,
          "verl_packing_report");
  auto participants = item(result, "participating");
  require(PyList_CheckExact(participants.ptr()) && nb::len(participants) > 0 &&
              nb::len(participants) <= 65536 &&
              (state.participating.is_none() ||
               participants.is(state.participating)),
          "verl_packing_participation");
  auto counts = item(result, "counters");
  require(
      PyDict_CheckExact(counts.ptr()) && nb::len(counts) == kPackingKeys.size(),
      "verl_packing_report");
  PackingCounts increment{};
  for (std::size_t i = 0; i < increment.size(); ++i)
    increment[i] = integer(item(counts, kPackingKeys[i]),
                           std::numeric_limits<std::uint64_t>::max());
  const auto total = [](const auto& batches) {
    std::uint64_t rows{};
    for (const auto& batch : batches)
      rows += static_cast<std::uint64_t>(batch.size());
    return rows;
  };
  const std::uint64_t expected_elided =
      (resolved_plan.packed && state.toggles.witness_elision)
          ? total(resolved_plan.witness)
          : 0;
  require(
      increment[0] == static_cast<std::uint64_t>(resolved_plan.packed) &&
          increment[1] == static_cast<std::uint64_t>(!resolved_plan.packed) &&
          increment[2] == total(resolved_plan.gradient) &&
          increment[3] == total(resolved_plan.witness) &&
          increment[4] == expected_elided &&
          increment[5] == (probe ? resolved_plan.witness.front().size() : 0) &&
          increment[6] == static_cast<std::uint64_t>(probe) &&
          increment[7] <= nb::len(participants),
      "verl_packing_report");
  for (std::size_t i = 0; i < increment.size(); ++i) {
    require(increment[i] <=
                std::numeric_limits<std::uint64_t>::max() - state.packing[i],
            "verl_packing_counter");
    state.packing[i] += increment[i];
  }
  state.participating = participants;
  ++state.packing_updates;
  return item(result, "output");
}
struct WorkerUpdateInput {
  nb::handle worker;
  nb::handle data;
  nb::handle upstream;
};
nb::object update_worker(WorkerUpdateInput input) {
  const auto worker = input.worker;
  const auto data = input.data;
  const auto upstream = input.upstream;
  // The thin shim supplies the actual bound upstream method; arbitrary client
  // callbacks cannot substitute a different training path under a valid lease.
  require(attr(upstream, "__self__").is(worker), "verl_worker_owner");
  require(
      nb::cast<bool>(module("builtins")
                         .attr("isinstance")(
                             data, module("tensordict").attr("TensorDict"))),
      "verl_tensor_dict");
  auto marker = import_function("verl.utils.tensordict_utils", "get")(
      data, kMarker, nb::none());
  if (marker.is_none()) {
    auto owners = module("builtins").attr("list")(leases().attr("values")());
    for (auto value : nb::borrow<nb::list>(owners)) {
      auto held = object(value);
      auto& known = nb::cast<WorkerLease&>(held);
      if (!known.worker_ref().is(worker)) continue;
      LeaseUse use(held, known);
      require(!known.armed, "verl_batch_marker");
      known.active = true;
      try {
        auto result = object(upstream)(data);
        worker_owned(known, held);
        require(!known.poisoned, "verl_poisoned_lease");
        known.active = false;
        return result;
      } catch (...) {
        known.active = false;
        throw;
      }
    }
    return object(upstream)(data);
  }
  require(PyDict_CheckExact(marker.ptr()) &&
              (nb::len(marker) == 2 || nb::len(marker) == 3),
          "verl_batch_marker");
  const auto id = text(item(marker, "lease_id"), 64);
  auto owner = lease_owner(worker_key(worker, id));
  auto& state = nb::cast<WorkerLease&>(owner);
  LeaseUse use(owner, state);
  verify_worker(worker, state);
  if (nb::len(marker) == 3) {
    require(boolean(item(marker, "fused")) == state.toggles.rescore_fusion,
            "verl_batch_marker");
  }
  require(state.armed && !state.active &&
              integer(item(marker, "generation")) == state.generation,
          "verl_batch_sequence");
  require(integer(attr(data, "shape")[0]) == state.rows / state.dp,
          "verl_batch_geometry");
  auto tu = module("verl.utils.tensordict_utils");
  require(integer(tu.attr("get")(data, "epochs", 1)) == 1 &&
              integer(tu.attr("get")(data, "mini_batch_size")) == state.rows,
          "verl_batch_geometry");
  state.active = true;
  try {
    auto output = object(upstream)(data);
    worker_owned(state, owner);
    require(!state.poisoned, "verl_poisoned_lease");
    if (state.toggles.uses_packing_hook() && !state.observe)
      require(state.packing_updates == state.generation,
              "verl_packing_sequence");
    state.active = false;
    state.armed = false;
    return output;
  } catch (...) {
    state.active = false;
    state.armed = false;
    throw;
  }
}
nb::object worker_loss(nb::handle model_output, nb::handle data,
                       nb::handle dp_group, const std::string& id) {
  auto owner = lease_owner(id);
  auto& state = nb::cast<WorkerLease&>(owner);
  LeaseUse use(owner, state, true);
  auto worker = state.worker_ref();
  require(!worker.is_none(), "verl_worker_owner");
  require(
      nb::cast<bool>(module("builtins")
                         .attr("isinstance")(
                             data, module("tensordict").attr("TensorDict"))),
      "verl_tensor_dict");
  auto marker = import_function("verl.utils.tensordict_utils", "get")(
      data, kMarker, nb::none());
  const bool pass_through_loss =
      !state.toggles.rescore_fusion && !state.toggles.uses_packing_hook();
  require(state.observe || !marker.is_none() ||
              (!state.active && !state.armed) ||
              (pass_through_loss && !state.armed),
          "verl_batch_marker");
  if (marker.is_none() || state.observe) {
    auto result = state.original_loss(nb::arg("model_output") = model_output,
                                      nb::arg("data") = data,
                                      nb::arg("dp_group") = dp_group);
    worker_owned(state, owner);
    return result;
  }
  require(PyDict_CheckExact(marker.ptr()) &&
              (nb::len(marker) == 2 || nb::len(marker) == 3),
          "verl_batch_marker");
  require(state.active && state.armed &&
              integer(item(marker, "generation")) == state.generation &&
              text(item(marker, "lease_id"), 64) == state.id,
          "verl_batch_sequence");
  const bool fused = nb::len(marker) == 3 ? boolean(item(marker, "fused"))
                                          : state.toggles.rescore_fusion;
  require(fused == state.toggles.rescore_fusion, "verl_batch_marker");
  verify_worker(worker, state);
  if (!fused) {
    auto result = state.original_loss(nb::arg("model_output") = model_output,
                                      nb::arg("data") = data,
                                      nb::arg("dp_group") = dp_group);
    worker_owned(state, owner);
    return result;
  }
  auto mask = item(data, "response_mask");
  require(nb::cast<bool>(
              module("builtins")
                  .attr("isinstance")(mask, module("torch").attr("Tensor"))) &&
              boolean(attr(mask, "is_nested")),
          "verl_response_shape");
  require(PyDict_CheckExact(model_output.ptr()) &&
              nb::cast<bool>(
                  module("builtins")
                      .attr("isinstance")(item(model_output, "log_probs"),
                                          module("torch").attr("Tensor"))),
          "verl_model_output");
  auto padding = module("verl.workers.utils.padding");
  auto response =
      padding
          .attr("no_padding_2_padding")(item(model_output, "log_probs"), data)
          .attr("detach")();
  auto owned = attr(data, "clone")(nb::arg("recurse") = false);
  owned[nb::str("old_log_probs")] =
      padding.attr("response_to_nested")(response, mask);
  auto result = state.original_loss(nb::arg("model_output") = model_output,
                                    nb::arg("data") = owned,
                                    nb::arg("dp_group") = dp_group);
  worker_owned(state, owner);
  return result;
}
}  // namespace
void register_hooks(nb::module_& output) {
  auto worker_type = nb::class_<WorkerLease>(output, "_WorkerLease");
  auto trainer_type = nb::class_<TrainerLease>(output, "_TrainerLease");
  (void)worker_type;
  (void)trainer_type;
  output.def("megatron_source_pins", [] {
    nb::dict pins;
    for (const auto& pin : akavion::verl::megatron_source_pins()) {
      pins[nb::str(pin.path.data(), pin.path.size())] =
          nb::str(pin.git_blob_sha1.data(), pin.git_blob_sha1.size());
    }
    return pins;
  });
  output.def("fast_weight_sync_enabled", [](nb::handle trainer) {
    return safe([&] {
      auto owner = trainer_owner(trainer);
      const auto& state = nb::cast<TrainerLease&>(owner);
      return !state.baseline && !state.observe && !state.poisoned &&
             !state.released && state.toggles.fast_weight_sync;
    });
  });
  output.def("record_weight_sync", [](nb::handle trainer, nb::handle kind) {
    return safe([&] {
      auto owner = trainer_owner(trainer);
      auto& state = nb::cast<TrainerLease&>(owner);
      LeaseUse use(owner, state);
      const auto tag = text(kind, 64);
      if (tag == "initial_elided") {
        require(state.weight_sync.initial_syncs_elided <
                    std::numeric_limits<std::uint64_t>::max(),
                "verl_weight_sync_counter");
        ++state.weight_sync.initial_syncs_elided;
      } else if (tag == "stationary_skipped") {
        require(state.weight_sync.stationary_sync_skips <
                    std::numeric_limits<std::uint64_t>::max(),
                "verl_weight_sync_counter");
        ++state.weight_sync.stationary_sync_skips;
      } else if (tag == "executed") {
        require(state.weight_sync.executed_syncs <
                    std::numeric_limits<std::uint64_t>::max(),
                "verl_weight_sync_counter");
        ++state.weight_sync.executed_syncs;
      } else {
        throw Failure{"verl_weight_sync_kind"};
      }
    });
  });
  // Diagnostic only: returns locally observed facts, never an admission or
  // lease.
  output.def("inspect_model", [](nb::handle model, nb::handle config) {
    return safe([&] {
      auto facts = model_facts(model, config);
      nb::dict result;
      result["sha256"] = digest(canonical(
          facts, {.bytes = kModelSnapshotBytes, .nodes = kModelSnapshotNodes}));
      result["facts"] = facts;
      return result;
    });
  });
  output.def("inspect_stack", [] {
    return safe([] {
      pinned_sources();
      stack();
      auto original = module("verl.trainer.main_ppo")
                          .attr("TaskRunnerV1")
                          .attr("__ray_metadata__")
                          .attr("modified_class");
      for (const auto* method : {"run", "__init__"}) {
        const auto qualified = std::string("TaskRunnerV1.") + method;
        loaded_function(
            original.attr(method),
            FunctionIdentity{"verl.trainer.main_ppo", qualified.c_str()});
      }
      nb::dict result;
      result["scope"] = "read_only_source_and_stack_inspection_not_admission";
      nb::list sources;
      record_layer(&sources, FunctionIdentity{"ray.util.tracing.tracing_helper",
                                              "_resume_span"});
      result["sources"] = sources;
      return result;
    });
  });
  output.attr("_worker_leases") = nb::dict();
  output.attr("_trainer_leases") = nb::dict();
  output.def("trainer_construct", [](nb::handle trainer) {
    return safe([&] {
      auto registry = trainer_leases();
      auto key = trainer_key(trainer);
      // Retain active owners independently of mutable customer attributes.
      // Reclaim only dead, uninitialized/released leases; never discard ready
      // workers or a pending sentinel on an abandoned trainer.
      auto keys = module("builtins").attr("list")(registry.attr("keys")());
      for (auto candidate : nb::borrow<nb::list>(keys)) {
        auto held = object(registry[candidate]);
        const auto& known = nb::cast<TrainerLease&>(held);
        if (known.trainer_ref().is_none() && !known.busy && !known.ready &&
            !known.pending)
          registry.attr("pop")(candidate);
      }
      if (registry.contains(key) || nb::hasattr(trainer, kState)) {
        auto existing = trainer_owner(trainer);
        require(nb::cast<TrainerLease&>(existing).released &&
                    !nb::cast<TrainerLease&>(existing).busy,
                "verl_reentrant_lease");
      }
      require(nb::len(registry) < 64, "verl_trainer_lease_limit");
      auto state = std::make_unique<TrainerLease>();
      state->trainer_ref = module("weakref").attr("ref")(trainer);
      state->mode = text(attr(trainer, "trainer_mode"), 64);
      const auto mode = environment("AKAVION_MODE", "baseline");
      const auto strategy = environment("AKAVION_STRATEGY", "baseline");
      const auto unavailable = environment("AKAVION_ON_UNAVAILABLE", "refuse");
      require(mode == "baseline" || mode == "off" || mode == "observe" ||
                  mode == "optimize",
              "verl_mode");
      require(strategy == "baseline" || strategy == "old_logprob_reuse" ||
                  strategy == "composed_exact" ||
                  strategy == "configured_schedule",
              "verl_strategy");
      require(unavailable == "baseline" || unavailable == "refuse",
              "verl_fallback");
      state->requested_strategy = strategy;
      state->toggles = parse_toggles(strategy);
      state->baseline = mode == "baseline" || mode == "off" ||
                        strategy == "baseline" || !state->toggles.any();
      state->observe = mode == "observe";
      state->fallback = unavailable == "baseline";
      state->composed = strategy == "composed_exact";
      require(nb::cast<bool>(
                  module("builtins")
                      .attr("isinstance")(
                          trainer, module("verl.trainer.ppo.v1.trainer_sync")
                                       .attr("PPOTrainerSync"))),
              "verl_trainer_type");
      for (const auto* method :
           {"_compute_old_log_prob", "_update_actor", "_init_resource_pool_mgr",
            "__init__", "fit", "on_init_end", "on_sample_end", "on_step_end"}) {
        const auto qualified =
            std::string("register.<locals>.AkavionSync.") + method;
        loaded_function(
            attr(trainer, method),
            FunctionIdentity{"akavion_verl_bridge", qualified.c_str()});
      }
      if (!state->baseline) {
        try {
          const auto actor_strategy =
              text(attr(attr(attr(attr(trainer, "config"), "actor_rollout_ref"),
                             "actor"),
                        "strategy"),
                   64);
          state->actor_strategy = actor_strategy;
          pinned_sources(actor_strategy == "megatron");
          stack();
          validate_trainer_startup(trainer, *state);
        } catch (...) {
          const auto cause = std::current_exception();
          if (control_exception(cause) || !state->fallback) throw;
          PyErr_Clear();
          state->baseline = true;
          state->reason = "verl_configuration_unavailable";
        }
      }
      auto result = runtime_status(*state);
      auto owned = nb::cast(state.get(), nb::rv_policy::take_ownership);
      auto* transferred = state.release();
      require(transferred == nb::cast<TrainerLease*>(owned),
              "verl_native_ownership");
      registry[key] = owned;
      LeaseUse use(owned, *transferred);
      nb::setattr(trainer, kState, owned);
      trainer_owned(trainer, owned);
      return result;
    });
  });
  output.def("configure_workers", [](nb::handle trainer,
                                     nb::handle worker_type) {
    return safe([&] {
      auto owner = trainer_owner(trainer);
      auto& state = nb::cast<TrainerLease&>(owner);
      LeaseUse use(owner, state);
      if (state.baseline) return;
      auto roles = module("verl.trainer.ppo.utils").attr("Role");
      auto mapping = attr(trainer, "role_worker_mapping");
      for (const auto& names :
           {std::pair{"akavion_prepare", "prepare"},
            std::pair{"akavion_arm", "arm"},
            std::pair{"akavion_release", "release"},
            std::pair{"akavion_weight_digest", "weight_digest"},
            std::pair{"update_actor", "update"}}) {
        const auto qualified = std::string("register.<locals>.") + names.second;
        loaded_function(
            attr(worker_type, names.first),
            FunctionIdentity{"akavion_verl_bridge", qualified.c_str()});
      }
      auto remote = module("ray").attr("remote")(worker_type);
      unsigned assigned = 0;
      for (const auto* role : {"Actor", "ActorRollout", "ActorRolloutRef"}) {
        auto key = roles.attr(role);
        if (nb::cast<bool>(mapping.attr("__contains__")(key))) {
          mapping[key] = remote;
          ++assigned;
        }
      }
      require(assigned == 1, "verl_worker_mapping");
    });
  });
  output.def("initialize_trainer", [](nb::handle trainer) {
    return safe([&] { return initialize_trainer(trainer); });
  });
  output.def("prepare_worker", [](nb::handle worker, nb::handle contract) {
    return safe(
        [&] { return prepare_worker(WorkerPrepareInput{worker, contract}); });
  });
  output.def("engine_batch", [](nb::args arguments) {
    return safe([&] {
      require(arguments.size() == 4, "verl_argument_count");
      return engine_batch(arguments[0], arguments[1], boolean(arguments[2]),
                          text(arguments[3], 64));
    });
  });
  output.def("arm_worker", [](nb::args arguments) {
    return safe([&] {
      require(arguments.size() == 4, "verl_argument_count");
      const auto worker = arguments[0];
      const auto id_value = arguments[1];
      const auto generation = arguments[2];
      const auto rows = arguments[3];
      const auto id = text(id_value, 64);
      auto owner = lease_owner(worker_key(worker, id));
      auto& state = nb::cast<WorkerLease&>(owner);
      LeaseUse use(owner, state);
      verify_worker(worker, state);
      const auto next = integer(generation);
      const auto count = integer(rows, 140737488289792ULL);
      require(!state.armed && !state.active && state.generation < 2147483647 &&
                  next == state.generation + 1,
              "verl_batch_sequence");
      require(count > 0 && count % state.dp == 0, "verl_batch_geometry");
      state.generation = next;
      state.rows = count;
      state.armed = true;
      return report(state);
    });
  });
  output.def("release_worker", [](nb::handle worker, nb::handle id) {
    return safe([&] { return release_worker(worker, text(id, 64)); });
  });
  output.def("old_log_prob", [](nb::handle trainer, nb::handle batch,
                                nb::handle metrics, nb::handle baseline) {
    return safe([&] {
      return old_log_prob(OldLogInput{trainer, batch, metrics, baseline});
    });
  });
  output.def("update_worker", [](nb::handle worker, nb::handle data,
                                 nb::handle upstream) {
    return safe([&] {
      return update_worker(WorkerUpdateInput{worker, data, upstream});
    });
  });
  output.def(
      "worker_loss",
      [](nb::handle model_output, nb::handle data, nb::handle dp_group,
         nb::handle id) {
        return safe([&] {
          return worker_loss(model_output, data, dp_group, text(id, 64));
        });
      },
      nb::arg("model_output"), nb::arg("data"), nb::arg("dp_group").none(),
      nb::arg("lease_id"));
  output.def("update_trainer", [](nb::args arguments) {
    return safe([&] {
      require(arguments.size() == 4, "verl_argument_count");
      const auto trainer = arguments[0];
      const auto batch = arguments[1];
      const auto metrics = arguments[2];
      const auto upstream = arguments[3];
      auto owner = trainer_owner(trainer);
      auto& state = nb::cast<TrainerLease&>(owner);
      LeaseUse use(owner, state);
      require(attr(upstream, "__self__").is(trainer), "verl_trainer_owner");
      if (state.baseline || state.observe)
        return object(upstream)(batch, metrics);
      if (!state.toggles.rescore_fusion && !state.toggles.uses_packing_hook()) {
        trainer_unchanged(trainer, state);
        auto result = object(upstream)(batch, metrics);
        trainer_owned(trainer, owner);
        ++state.optimized_updates;
        return result;
      }
      require(state.pending, "verl_batch_sequence");
      trainer_unchanged(trainer, state);
      require(
          canonical(attr(batch, "keys")) == state.batch_keys &&
              canonical(attr(batch, "partition_id")) == state.batch_partition &&
              nb::len(nb::handle(batch)) == state.rows &&
              integer(attr(trainer, "global_steps")) == state.batch_step,
          "verl_batch_identity");
      auto marker = get(attr(batch, "extra_info"), kMarker);
      if (!marker.is_none())
        require(text(item(marker, "lease_id"), 64) == state.id &&
                    integer(item(marker, "generation")) == state.generation,
                "verl_batch_marker");
      nb::dict restored;
      restored["lease_id"] = state.id;
      restored["generation"] = state.generation;
      if (!state.toggles.rescore_fusion ||
          state.requested_strategy == "configured_schedule")
        restored["fused"] = state.toggles.rescore_fusion;
      attr(batch, "extra_info")[nb::str(kMarker)] = restored;
      auto result = object(upstream)(batch, metrics);
      trainer_owned(trainer, owner);
      state.pending = false;
      ++state.optimized_updates;
      attr(batch, "extra_info").attr("pop")(kMarker, nb::none());
      return result;
    });
  });
  output.def(
      "release_trainer",
      [](nb::handle trainer, nb::handle cause) {
        try {
          return safe([&] {
            auto owner = trainer_owner(trainer);
            auto& state = nb::cast<TrainerLease&>(owner);
            LeaseUse use(owner, state, false, true);
            require(state.trainer_ref().is(trainer),
                    "verl_trainer_owner_changed");
            if (state.pending || !cause.is_none()) state.poisoned = true;
            release_group(state);
            state.pending = false;
            state.released = true;
            trainer_leases().attr("pop")(trainer_key(trainer), nb::none());
          });
        } catch (...) {
          // The trampoline re-raises its original active control exception,
          // even if cleanup fails before acquiring an owner. Retained active
          // owners are never removed on failed cleanup.
          if (control_value(cause)) return;
          throw;
        }
      },
      nb::arg("trainer"), nb::arg("cause") = nb::none());
  output.def("run_task_runner", [](nb::handle config, nb::handle trainer_type) {
    return safe([&] {
      const auto mode = environment("AKAVION_MODE", "baseline");
      const auto strategy = environment("AKAVION_STRATEGY", "baseline");
      require(mode == "baseline" || mode == "off" || mode == "observe" ||
                  mode == "optimize",
              "verl_mode");
      require(strategy == "baseline" || strategy == "old_logprob_reuse" ||
                  strategy == "composed_exact" ||
                  strategy == "configured_schedule",
              "verl_strategy");
      const auto toggles = parse_toggles(strategy);
      auto original = module("verl.trainer.main_ppo")
                          .attr("TaskRunnerV1")
                          .attr("__ray_metadata__")
                          .attr("modified_class");
      loaded_function(
          original.attr("run"),
          FunctionIdentity{"verl.trainer.main_ppo", "TaskRunnerV1.run"});
      loaded_function(
          original.attr("__init__"),
          FunctionIdentity{"verl.trainer.main_ppo", "TaskRunnerV1.__init__"});
      static std::atomic_flag in_use = ATOMIC_FLAG_INIT;
      require(!in_use.test_and_set(), "verl_registry_busy");
      struct Slot {
        std::atomic_flag& busy;
        bool poisoned{};
        ~Slot() {
          if (!poisoned) busy.clear();
        }
      } slot{in_use};
      auto runner = original();
      if (mode == "baseline" || mode == "off" || strategy == "baseline" ||
          !toggles.any()) {
        runner.attr("run")(config);
        nb::dict status;
        status["schema"] = "akavion.verl-runtime.v1";
        status["status"] = "released";
        status["released"] = true;
        status["poisoned"] = false;
        status["pending_generation"] = false;
        status["strategy"] = "baseline";
        status["optimized_updates"] = 0;
        return status;
      }
      const auto actor_strategy = text(
          attr(attr(attr(config, "actor_rollout_ref"), "actor"), "strategy"),
          64);
      pinned_sources(actor_strategy == "megatron");
      stack();
      require(
          boolean(attr(attr(config, "trainer"), "use_v1")) &&
              text(attr(attr(attr(config, "trainer"), "v1"), "trainer_mode"),
                   64) == "sync",
          "verl_trainer_mode");
      auto registry =
          module("verl.trainer.ppo.v1.trainer_base").attr("TRAINER_REGISTRY");
      require(PyDict_CheckExact(registry.ptr()), "verl_trainer_registry");
      auto key = nb::str("sync");
      auto prior = object(registry[key]);
      require(prior.is(module("verl.trainer.ppo.v1.trainer_sync")
                           .attr("PPOTrainerSync")),
              "verl_trainer_registry");
      struct Restore {
        nb::object registry, key, prior;
        Slot& slot;
        void restore() {
          // Exact dict mutation invokes no customer callback. A failed
          // restoration keeps the registry reservation closed and propagates
          // its error; never acknowledge successful cleanup in that case.
          if (PyDict_SetItem(registry.ptr(), key.ptr(), prior.ptr()) != 0) {
            slot.poisoned = true;
            throw nb::python_error();
          }
        }
        ~Restore() = default;
      } restore{registry, key, prior, slot};
      try {
        require(
            PyDict_SetItem(registry.ptr(), key.ptr(), trainer_type.ptr()) == 0,
            "verl_trainer_registry");
        runner.attr("run")(config);
      } catch (...) {
        const auto cause = std::current_exception();
        try {
          restore.restore();
        } catch (...) {
          if (control_exception(cause)) std::rethrow_exception(cause);
          throw;
        }
        std::rethrow_exception(cause);
      }
      restore.restore();
      auto trainer = runner.attr("trainer");
      auto owner = trainer_owner(trainer);
      auto snapshot = nb::cast<TrainerLease&>(owner);
      return runtime_status(snapshot);
    });
  });
  output.def("runtime_status", [](nb::handle trainer) {
    return safe([&] {
      auto owner = trainer_owner(trainer);
      auto snapshot = nb::cast<TrainerLease&>(owner);
      return runtime_status(snapshot);
    });
  });
}
}  // namespace akavion::verl
