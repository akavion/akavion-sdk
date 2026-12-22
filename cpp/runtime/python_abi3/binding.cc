// C++ runtime binding using the CPython 3.11 limited API.
#define Py_LIMITED_API 0x030B0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "akavion/protocol/strategy_config.h"
#include "akavion/runtime/runtime_filesystem.h"
#include "akavion/runtime/runtime_outbox.h"
#include "akavion/runtime/runtime_rules.h"
#include "identity.h"

namespace {
namespace r = akavion::runtime;
namespace t = akavion::protocol::telemetry;
struct PythonError {};
struct Ref {
  mutable PyObject* p{};
  Ref(PyObject* value = nullptr) : p(value) {}
  ~Ref() {
    if (p) Py_DecRef(p);
  }
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  Ref(Ref&& v) noexcept : p(std::exchange(v.p, nullptr)) {}
  PyObject* release() const { return std::exchange(p, nullptr); }
};
PyObject* checked(PyObject* p) {
  if (!p) throw PythonError{};
  return p;
}
[[noreturn]] void error(PyObject* type, std::string_view message) {
  if (message.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX))
    throw std::bad_alloc{};
  Ref value(checked(PyUnicode_DecodeUTF8(
      message.data(), static_cast<Py_ssize_t>(message.size()), "strict")));
  PyErr_SetObject(type, value.p);
  throw PythonError{};
}
[[noreturn]] void value_error(std::string_view message) {
  error(PyExc_ValueError, message);
}
template <class F>
PyObject* boundary(F&& f) noexcept {
  try {
    return f();
  } catch (const PythonError&) {
    return nullptr;
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "native_runtime_failure");
    return nullptr;
  }
}
PyObject* none() {
  Py_IncRef(Py_None);
  return Py_None;
}
PyObject* text(std::string_view s) {
  if (s.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX))
    throw std::bad_alloc{};
  return checked(PyUnicode_DecodeUTF8(
      s.data(), static_cast<Py_ssize_t>(s.size()), "strict"));
}
PyObject* bytes(std::string_view s) {
  if (s.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX))
    throw std::bad_alloc{};
  return checked(
      PyBytes_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size())));
}
PyObject* number(std::uint64_t n) {
  return checked(PyLong_FromUnsignedLongLong(n));
}
PyObject* boolean(bool b) { return checked(PyBool_FromLong(b)); }
PyObject* optional(std::optional<std::uint64_t> n) {
  return n ? number(*n) : none();
}
PyObject* tuple(std::initializer_list<Ref> values) {
  Ref out(checked(PyTuple_New(static_cast<Py_ssize_t>(values.size()))));
  Py_ssize_t i = 0;
  for (const auto& v : values) {
    if (PyTuple_SetItem(out.p, i++, v.release()) < 0) throw PythonError{};
  }
  return out.release();
}
[[noreturn]] void downcast(PyObject* p, const char* target) {
  // PyO3 uses qualname and a placeholder when its strict UTF-8 conversion
  // fails.
  Ref name(PyType_GetQualName(Py_TYPE(p)));
  std::string from = "<failed to extract type name>";
  if (name.p) {
    Py_ssize_t n{};
    if (const char* value = PyUnicode_AsUTF8AndSize(name.p, &n))
      from.assign(value, static_cast<std::size_t>(n));
    else
      PyErr_Clear();
  } else
    PyErr_Clear();
  error(PyExc_TypeError,
        "'" + from + "' object cannot be converted to '" + target + "'");
}
void prefix_type_error(std::string_view prefix) {
  if (PyErr_Occurred() != PyExc_TypeError) return;
  PyObject *type{}, *value{}, *trace{};
  PyErr_Fetch(&type, &value, &trace);
  PyErr_NormalizeException(&type, &value, &trace);
  Ref t(type), v(value), tb(trace);
  Ref description(checked(PyObject_Str(value)));
  Py_ssize_t n{};
  const char* data = PyUnicode_AsUTF8AndSize(description.p, &n);
  if (!data) throw PythonError{};
  const std::string message =
      std::string(prefix) + std::string(data, static_cast<std::size_t>(n));
  Ref message_object(text(message));
  Ref replacement(checked(PyObject_CallFunctionObjArgs(
      PyExc_TypeError, message_object.p, nullptr)));
  Ref cause(PyException_GetCause(value));
  PyException_SetCause(replacement.p, cause.release());
  PyErr_SetObject(PyExc_TypeError, replacement.p);
}
std::string public_name(std::string function) {
  if (function == "module_identity") return "identity";
  if (function == "counters_new") return "Counters.__new__";
  if (function == "outbox_new") return "Outbox.__new__";
  for (const auto& [prefix, type] : {std::pair{"session_", "Session."},
                                     {"counters_", "Counters."},
                                     {"outbox_", "Outbox."},
                                     {"ticket_", "AppendTicket."}}) {
    if (function.starts_with(prefix)) {
      auto method = function.substr(std::char_traits<char>::length(prefix));
      if (function == "counters_take") method = "take_phase_ns";
      if (function == "outbox_allows") method = "allows_kind";
      if (function == "outbox_next") method = "next_seq";
      if (function == "outbox_begin") method = "begin_append";
      if (function == "outbox_finish") method = "finish_append";
      if (function == "outbox_pending") method = "pending_ticket";
      return std::string(type) + method;
    }
  }
  return function;
}
std::string string(PyObject* p) {
  if (!PyUnicode_Check(p)) downcast(p, "PyString");
  Py_ssize_t size{};
  const char* data = PyUnicode_AsUTF8AndSize(p, &size);
  if (!data) throw PythonError{};
  return {data, static_cast<std::size_t>(size)};
}
std::string_view raw(PyObject* p) {
  if (!PyBytes_Check(p)) downcast(p, "PyBytes");
  char* data{};
  Py_ssize_t size{};
  if (PyBytes_AsStringAndSize(p, &data, &size) < 0) throw PythonError{};
  return {data, static_cast<std::size_t>(size)};
}
std::uint64_t unsigned64(PyObject* p) {
  Ref index(checked(PyNumber_Index(p)));
  const auto n = PyLong_AsUnsignedLongLong(index.p);
  if (PyErr_Occurred()) throw PythonError{};
  return n;
}
std::optional<std::uint64_t> opt_uint(PyObject* p) {
  return p == Py_None ? std::nullopt : std::optional{unsigned64(p)};
}
bool bool_arg(PyObject* p) {
  if (PyBool_Check(p)) return p == Py_True;
  // Pinned PyO3 also accepts the named numpy boolean scalar types. This
  // recognizes their existing special-method contract without importing numpy.
  Ref module(PyObject_GetAttrString(reinterpret_cast<PyObject*>(Py_TYPE(p)),
                                    "__module__"));
  if (!module.p) PyErr_Clear();
  const auto matches = [](PyObject* value, const char* expected) {
    const int compared = PyUnicode_CompareWithASCIIString(value, expected);
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    return compared == 0;
  };
  if (!module.p || !PyUnicode_Check(module.p) || !matches(module.p, "numpy"))
    downcast(p, "PyBool");
  Ref name(PyType_GetName(Py_TYPE(p)));
  if (!name.p) PyErr_Clear();
  if (name.p && (matches(name.p, "bool_") || matches(name.p, "bool"))) {
    Ref method(PyObject_GetAttrString(reinterpret_cast<PyObject*>(Py_TYPE(p)),
                                      "__bool__"));
    if (!method.p) {
      PyErr_Clear();
      Ref type_repr(
          checked(PyObject_Repr(reinterpret_cast<PyObject*>(Py_TYPE(p)))));
      const std::string message = "object of type '" + string(type_repr.p) +
                                  "' does not define a '__bool__' conversion";
      error(PyExc_TypeError, message);
    }
    // Match PyO3 lookup_special: bind an actual descriptor slot, otherwise
    // call the supplied callable without injecting an instance argument.
    const auto get = reinterpret_cast<descrgetfunc>(
        PyType_GetSlot(Py_TYPE(method.p), Py_tp_descr_get));
    Ref bound(
        get ? checked(get(method.p, p, reinterpret_cast<PyObject*>(Py_TYPE(p))))
            : nullptr);
    Ref result(checked(PyObject_CallNoArgs(bound.p ? bound.p : method.p)));
    if (!PyBool_Check(result.p)) downcast(result.p, "PyBool");
    return result.p == Py_True;
  }
  downcast(p, "PyBool");
}
std::optional<std::string> opt_string(PyObject* p) {
  return p == Py_None ? std::nullopt : std::optional{string(p)};
}
std::string vector_bytes(PyObject* p) {
  if (PyUnicode_Check(p))
    error(PyExc_TypeError, "Can't extract `str` to `Vec`");
  if (!PySequence_Check(p)) downcast(p, "Sequence");
  const auto length = PySequence_Size(p);
  if (length < 0) PyErr_Clear();
  Ref iterator(checked(PyObject_GetIter(p)));
  std::string result;
  if (length > 0) result.reserve(static_cast<std::size_t>(length));
  while (auto* next = PyIter_Next(iterator.p)) {
    Ref item(next);
    const long v = PyLong_AsLong(item.p);
    if (PyErr_Occurred()) throw PythonError{};
    if (v < 0)
      error(PyExc_OverflowError, "number too small to fit in target type");
    if (v > 255)
      error(PyExc_OverflowError, "number too large to fit in target type");
    result.push_back(static_cast<char>(v));
  }
  if (PyErr_Occurred()) throw PythonError{};
  return result;
}
// Pinned PyO3 signatures: Option parameters remain required unless explicit
// defaults exist.
class Args {
 public:
  // Positional tuple and keyword dict are distinct roles validated below.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  Args(const char* function, PyObject* args, PyObject* kwargs,
       std::initializer_list<const char*> names)
      : names_(names), function_(public_name(function)) {
    const auto n = PyTuple_Size(args);
    if (n < 0) throw PythonError{};
    if (names_.empty() && !function_.ends_with("__new__")) {
      const std::string name =
          function_ == "identity" || function_ == "source_manifest"
              ? "_native." + function_
              : function_;
      if (kwargs && PyDict_Size(kwargs) > 0)
        arity_error(name + "() takes no keyword arguments");
      if (n)
        arity_error(name + "() takes no arguments (" + std::to_string(n) +
                    " given)");
    }
    if (static_cast<std::size_t>(n) > names_.size())
      arity_error(function_ + "() takes " + std::to_string(names_.size()) +
                  " positional arguments but " + std::to_string(n) +
                  (n == 1 ? " was given" : " were given"));
    values_.resize(names_.size());
    for (Py_ssize_t i = 0; i < n; ++i)
      hold(static_cast<std::size_t>(i), PyTuple_GetItem(args, i));
    if (kwargs) {
      Py_ssize_t pos{};
      PyObject *key{}, *value{};
      while (PyDict_Next(kwargs, &pos, &key, &value)) {
        const auto name = ::string(key);
        std::size_t j{};
        for (; j < names_.size() && name != names_[j]; ++j) {
        }
        if (j == names_.size())
          arity_error(function_ + "() got an unexpected keyword argument '" +
                      name + "'");
        if (values_[j].p)
          arity_error(function_ + "() got multiple values for argument '" +
                      name + "'");
        hold(j, value);
      }
    }
    std::vector<std::string> missing;
    for (std::size_t i = 0; i < values_.size(); ++i)
      if (!values_[i].p) missing.push_back("'" + std::string(names_[i]) + "'");
    if (!missing.empty()) {
      std::string message = function_ + "() missing " +
                            std::to_string(missing.size()) +
                            " required positional argument" +
                            (missing.size() == 1 ? ": " : "s: ");
      for (std::size_t i = 0; i < missing.size(); ++i) {
        if (i)
          message += i + 1 == missing.size()
                         ? (missing.size() == 2 ? " and " : ", and ")
                         : ", ";
        message += missing[i];
      }
      arity_error(message);
    }
  }
  PyObject* operator[](std::size_t i) const { return values_.at(i).p; }

 private:
  // Retain each argument even if a reentrant conversion mutates a keyword
  // dictionary passed through the public embedding API.
  void hold(std::size_t i, PyObject* value) {
    Py_IncRef(value);
    values_.at(i).p = value;
  }
  [[noreturn]] static void arity_error(const std::string& message) {
    error(PyExc_TypeError, message);
  }
  template <class F>
  auto extract(std::size_t i, F&& f) const {
    try {
      return f(values_.at(i).p);
    } catch (const PythonError&) {
      prefix_type_error("argument '" + std::string(names_.at(i)) + "': ");
      throw;
    }
  }

 public:
  std::string string(std::size_t i) const { return extract(i, ::string); }
  std::string_view raw(std::size_t i) const { return extract(i, ::raw); }
  std::string vector_bytes(std::size_t i) const {
    return extract(i, ::vector_bytes);
  }
  std::uint64_t unsigned64(std::size_t i) const {
    return extract(i, ::unsigned64);
  }
  std::optional<std::uint64_t> opt_uint(std::size_t i) const {
    return extract(i, ::opt_uint);
  }
  std::optional<std::string> opt_string(std::size_t i) const {
    return extract(i, ::opt_string);
  }
  bool bool_arg(std::size_t i) const { return extract(i, ::bool_arg); }
  template <class F>
  auto input(F&& f) const {
    return extract(0, std::forward<F>(f));
  }

 private:
  std::vector<const char*> names_;
  std::string function_;
  std::vector<Ref> values_;
};
struct ModuleState {
  PyObject *session{}, *counters{}, *outbox{}, *ticket{}, *panic{};
};
ModuleState& state(PyObject* module) {
  auto* s = static_cast<ModuleState*>(PyModule_GetState(module));
  if (!s) throw PythonError{};
  return *s;
}
ModuleState& type_state(PyObject* self) {
  auto* s = static_cast<ModuleState*>(PyType_GetModuleState(Py_TYPE(self)));
  if (!s) throw PythonError{};
  return *s;
}
// Rust ThreadId is not recycled after a thread exits. OS/Python thread
// identifiers may be recycled, so use a checked native thread-local serial.
std::uint64_t current_thread() noexcept {
  static std::atomic<std::uint64_t> next{1};
  thread_local const auto token = []() noexcept {
    auto value = next.load(std::memory_order_relaxed);
    while (value < std::numeric_limits<std::uint64_t>::max()) {
      if (next.compare_exchange_weak(value, value + 1,
                                     std::memory_order_relaxed))
        return value;
    }
    return std::uint64_t{0};
  }();
  return token;
}
template <class T>
struct Object {
  PyObject_HEAD T* native;
  std::uint64_t owner;
  std::int32_t borrows;
};
template <class T>
PyObject* wrap(PyObject* type, T value) {
  const auto owner = current_thread();
  if (!owner) error(PyExc_RuntimeError, "native_thread_identity_exhausted");
  auto native = std::make_unique<T>(std::move(value));
  auto* p = reinterpret_cast<Object<T>*>(
      checked(PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(type), 0)));
  p->native = native.release();
  p->owner = owner;
  p->borrows = 0;
  return reinterpret_cast<PyObject*>(p);
}
// Rust unsendable Session rejects access on a different Python thread. A
// foreign-thread destruction intentionally leaks native data, like PyO3.
template <class T, bool Mutable = true>
class Borrow {
 public:
  explicit Borrow(PyObject* self) : p_(reinterpret_cast<Object<T>*>(self)) {
    if constexpr (std::is_same_v<T, r::Session>) {
      if (p_->owner != current_thread())
        error(type_state(self).panic,
              "Session is unsendable, but sent to another thread");
    }
    if (!p_->native) error(PyExc_RuntimeError, "uninitialized native object");
    if constexpr (Mutable) {
      if (p_->borrows) error(PyExc_RuntimeError, "Already borrowed");
      p_->borrows = -1;
    } else {
      if (p_->borrows < 0)
        error(PyExc_RuntimeError, "Already mutably borrowed");
      if (p_->borrows == std::numeric_limits<std::int32_t>::max())
        error(PyExc_RuntimeError, "Already borrowed");
      ++p_->borrows;
    }
  }
  ~Borrow() {
    if constexpr (Mutable)
      p_->borrows = 0;
    else
      --p_->borrows;
  }
  T& operator*() const { return *p_->native; }
  T* operator->() const { return p_->native; }

 private:
  Object<T>* p_;
};
template <class T>
void destroy(PyObject* self) noexcept {
  auto* p = reinterpret_cast<Object<T>*>(self);
  if constexpr (std::is_same_v<T, r::Session>) {
    if (p->owner != current_thread()) {
      PyErr_SetString(PyExc_RuntimeError,
                      "_native::python::Session is unsendable, but is being "
                      "dropped on another thread");
      p->native = nullptr;
      // Never expose a zero-refcount dying object to a Python unraisable hook.
      PyErr_WriteUnraisable(nullptr);
      // PyO3 also deliberately leaks native state on this path.
    }
  }
  std::unique_ptr<T> native(p->native);
  auto* type = Py_TYPE(self);
  auto free = reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free));
  free(self);
  Py_DecRef(reinterpret_cast<PyObject*>(type));
}
PyObject* denied_new(PyTypeObject* type, PyObject*, PyObject*) noexcept {
  return boundary([&]() -> PyObject* {
    Ref name(checked(PyType_GetName(type)));
    const char* n = PyUnicode_AsUTF8AndSize(name.p, nullptr);
    if (!n) throw PythonError{};
    const std::string message = "No constructor defined for " + std::string(n);
    error(PyExc_TypeError, message);
  });
}
r::HostIdentity identity() { return {AKAVION_M7_IDENTITY, "0.8.0"}; }
r::HostClock clock_now() {
  const auto elapsed = std::chrono::system_clock::now().time_since_epoch();
  if (elapsed < std::chrono::system_clock::duration::zero())
    return {std::nullopt};
  const auto seconds =
      std::chrono::duration_cast<std::chrono::seconds>(elapsed).count();
  return {static_cast<std::uint64_t>(seconds)};
}
template <class T>
T take(r::Result<T> result) {
  if (!result) value_error(result.error().code);
  return std::move(*result);
}
void take(r::Result<void> result) {
  if (!result) value_error(result.error().code);
}
PyObject* reason(r::Result<void> result) {
  return result ? none() : text(result.error().code);
}
PyObject* closed(r::Result<r::Session> result, ModuleState& s) {
  if (!result) return tuple({none(), text(result.error().code)});
  return tuple({wrap(s.session, std::move(*result)), none()});
}
PyObject* map(const std::map<std::string, std::uint64_t>& values) {
  Ref result(checked(PyDict_New()));
  for (const auto& [key, value] : values) {
    Ref k(text(key)), v(number(value));
    if (PyDict_SetItem(result.p, k.p, v.p) < 0) throw PythonError{};
  }
  return result.release();
}
Ref item(PyObject* mapping, const char* key, bool missing_none = false) {
  Ref name(text(key));
  auto* p = PyObject_GetItem(mapping, name.p);
  if (!p && missing_none && PyErr_ExceptionMatches(PyExc_KeyError)) {
    PyErr_Clear();
    return Ref(none());
  }
  return Ref(checked(p));
}
template <class F>
auto field(PyObject* mapping, const char* type, const char* key, F&& convert) {
  auto value = item(mapping, key);
  try {
    return convert(value.p);
  } catch (const PythonError&) {
    PyObject *kind{}, *cause{}, *trace{};
    PyErr_Fetch(&kind, &cause, &trace);
    PyErr_NormalizeException(&kind, &cause, &trace);
    Ref k(kind), c(cause), tb(trace);
    if (trace && PyException_SetTraceback(cause, trace) < 0)
      throw PythonError{};
    const std::string message =
        "failed to extract field " + std::string(type) + "." + key;
    Ref message_object(text(message));
    Ref replacement(checked(PyObject_CallFunctionObjArgs(
        PyExc_TypeError, message_object.p, nullptr)));
    PyException_SetCause(replacement.p, c.release());
    PyErr_SetObject(PyExc_TypeError, replacement.p);
    throw;
  }
}
std::string field_string(PyObject* m, const char* type, const char* key) {
  return field(m, type, key, string);
}
std::string field_bytes(PyObject* m, const char* type, const char* key) {
  return field(m, type, key, vector_bytes);
}
// CPython mandates this receiver/argument-tuple/keyword-dict callback shape.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
#define FUNCTION(name)                                            \
  PyObject* name([[maybe_unused]] PyObject* self, PyObject* args, \
                 PyObject* kwargs) noexcept
#define CALL_BEGIN \
  [[maybe_unused]] const char* api_name = __func__; return boundary([&]() -> PyObject* {
#define CALL_END \
  });
FUNCTION(module_identity) {
  CALL_BEGIN Args a(api_name, args, kwargs, {});
  return text(AKAVION_M7_IDENTITY);
  CALL_END
}
FUNCTION(implementation) {
  CALL_BEGIN Args a(api_name, args, kwargs, {});
  return text("cpp23");
  CALL_END
}
FUNCTION(source_manifest) {
  CALL_BEGIN Args a(api_name, args, kwargs, {});
  return text(AKAVION_M7_PYTHON_SOURCES);
  CALL_END
}
// Local fixed strategies select public mechanisms. These APIs confer no
// hosted authorization, certificate, benefit forecast or numerical guarantee.
struct LocalStrategyPlan {
  std::string_view composition;
  std::string_view verification;
  bool rescore_fusion{};
  bool zero_advantage_row_packing{};
  bool witness_elision{};
  bool fast_weight_sync{};
  bool session_supported{};
};
LocalStrategyPlan parse_local_strategy(std::string_view selector) {
  if (selector == "local/baseline@1") {
    return {"baseline", "baseline", false, false, false, false, true};
  }
  if (selector == "local/composed-exact@1") {
    return {"composed_exact",
            "runtime_checked_unverified",
            true,
            true,
            false,
            false,
            true};
  }
  if (selector == "local/witness-sync@1") {
    return {"configured_schedule",
            "runtime_checked_unverified",
            false,
            false,
            true,
            true,
            true};
  }
  if (selector == "local/all-optimizations@1") {
    return {"configured_schedule",
            "runtime_checked_unverified",
            true,
            true,
            true,
            true,
            true};
  }
  if (selector == "local/policy-input-projection@1") {
    // Input projection has a framework-owned staging lifecycle. It cannot
    // instantiate a TRL update session through local_session().
    return {"policy_input_projection",
            "runtime_checked_unverified",
            false,
            false,
            false,
            false,
            false};
  }
  const auto first = selector.find_first_not_of(" \t\r\n");
  if (first != std::string_view::npos && selector[first] == '{') {
    const auto parsed =
        akavion::protocol::strategy::StrategyConfigV4::parse(selector);
    if (!parsed) value_error("invalid_local_strategy");
    const auto& o = parsed->optimizations;
    const bool rf = o.rescore_fusion;
    const bool rp = o.zero_advantage_row_packing;
    const bool we = o.witness_elision;
    const bool fws = o.fast_weight_sync;
    if (!(rf || rp || we || fws)) {
      return {"baseline", "baseline", false, false, false, false, true};
    }
    if (rf && rp && !we && !fws) {
      return {"composed_exact",
              "runtime_checked_unverified",
              true,
              true,
              false,
              false,
              true};
    }
    return {"configured_schedule",
            "runtime_checked_unverified",
            rf,
            rp,
            we,
            fws,
            true};
  }
  value_error("invalid_local_strategy");
}
FUNCTION(local_strategy) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"selector"});
  const auto plan = parse_local_strategy(a.string(0));
  const auto bool_str = [](bool value) noexcept -> std::string_view {
    return value ? "true" : "false";
  };
  std::string out;
  out.reserve(256);
  out += R"({"schema":"akavion.local-strategy.v1","composition":")";
  out += plan.composition;
  out += R"(","rescore_fusion":)";
  out += bool_str(plan.rescore_fusion);
  out += R"(,"zero_advantage_row_packing":)";
  out += bool_str(plan.zero_advantage_row_packing);
  out += R"(,"witness_elision":)";
  out += bool_str(plan.witness_elision);
  out += R"(,"fast_weight_sync":)";
  out += bool_str(plan.fast_weight_sync);
  out += R"(,"authority":"local_selection","verification":")";
  out += plan.verification;
  out += R"("})";
  return text(out);
  CALL_END
}
FUNCTION(local_session) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"selector", "horizon", "artifact_sha256"});
  const auto plan = parse_local_strategy(a.string(0));
  if (!plan.session_supported) value_error("invalid_local_strategy");
  const auto horizon = a.unsigned64(1);
  const auto artifact = a.string(2);
  if (artifact.size() != 64 || !std::ranges::all_of(artifact, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      }))
    value_error("native_build_mismatch");
  const akavion::protocol::strategy::OptimizationsV4 opts{
      .rescore_fusion = plan.rescore_fusion,
      .zero_advantage_row_packing = plan.zero_advantage_row_packing,
      .witness_elision = plan.witness_elision,
      .fast_weight_sync = plan.fast_weight_sync,
  };
  auto session = take(r::Session::checked_schedule(
      horizon, horizon, opts, {artifact, AKAVION_M7_IDENTITY, "abi3-py311"},
      std::numeric_limits<std::uint64_t>::max()));
  return wrap(state(self).session, std::move(session));
  CALL_END
}
FUNCTION(decide) {
  CALL_BEGIN Args a(api_name, args, kwargs, {"facts"});
  return text(r::decide(a.string(0)));
  CALL_END
}
FUNCTION(admit) {
  CALL_BEGIN
  Args a(api_name, args, kwargs,
         {"manifest", "expected_manifest_sha256", "request", "response",
          "profile", "candidate"});
  const auto manifest = a.vector_bytes(0);
  const auto expected = a.string(1);
  const auto request = a.vector_bytes(2);
  const auto response = a.vector_bytes(3);
  const auto profile = a.vector_bytes(4);
  const auto candidate = a.vector_bytes(5);
  return closed(r::admit(manifest, expected, request, response, profile,
                         candidate, identity()),
                state(self));
  CALL_END
}
FUNCTION(live_session) {
  CALL_BEGIN
  Args a(api_name, args, kwargs,
         {"profile", "contract", "public_profile", "candidate", "strategy"});
  const auto profile = a.vector_bytes(0);
  const auto contract = a.vector_bytes(1);
  const auto public_profile = a.vector_bytes(2);
  const auto candidate = a.vector_bytes(3);
  const auto strategy = a.string(4);
  return closed(r::live_session(profile, contract, public_profile, candidate,
                                strategy, identity()),
                state(self));
  CALL_END
}
FUNCTION(pilot_live_session) {
  CALL_BEGIN
  Args a(api_name, args, kwargs,
         {"local", "candidate", "contract", "strategy", "entrypoint_sha256",
          "artifact_sha256"});
  const auto local = a.raw(0);
  const auto candidate = a.raw(1);
  const auto contract = a.raw(2);
  const auto strategy = a.string(3);
  const auto entrypoint = a.string(4);
  const auto artifact = a.string(5);
  return wrap(state(self).session,
              take(r::pilot_live_session(local, candidate, contract, strategy,
                                         entrypoint, artifact, identity())));
  CALL_END
}
FUNCTION(check_profile) {
  CALL_BEGIN Args a(api_name, args, kwargs, {"local", "candidate"});
  const auto local = a.raw(0);
  const auto candidate = a.raw(1);
  take(r::check_profile(local, candidate, identity()));
  return none();
  CALL_END
}
FUNCTION(check_live_arm) {
  CALL_BEGIN
  Args a(api_name, args, kwargs,
         {"raw", "worker_id", "trial_id", "native", "profile", "report"});
  const auto record = a.raw(0);
  const auto worker = a.string(1);
  const auto trial = a.string(2);
  const auto native = a.raw(3);
  const auto profile = a.raw(4);
  const auto report = a.raw(5);
  return bytes(
      take(r::check_live_arm(record, worker, trial, native, profile, report)));
  CALL_END
}
FUNCTION(pilot_request) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"input"});
  auto input = a.input([&](PyObject* mapping) {
    r::RequestInputs input;
    input.nonce = field_string(mapping, "RequestInputs", "nonce");
    input.registration = field_bytes(mapping, "RequestInputs", "registration");
    input.strategy = field_bytes(mapping, "RequestInputs", "strategy");
    input.profile = field_bytes(mapping, "RequestInputs", "profile");
    input.report = field(mapping, "RequestInputs", "report",
                         [](PyObject* value) -> std::optional<std::string> {
                           return value == Py_None
                                      ? std::nullopt
                                      : std::optional{vector_bytes(value)};
                         });
    input.intent = field_bytes(mapping, "RequestInputs", "intent");
    return input;
  });
  return bytes(take(r::pilot_request(input, clock_now())));
  CALL_END
}
FUNCTION(admit_in_process) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"input"});
  auto input = a.input([&](PyObject* mapping) {
    r::AdmissionInputs input;
    input.request = field_bytes(mapping, "AdmissionInputs", "request");
    input.response = field_bytes(mapping, "AdmissionInputs", "response");
    input.local_profile =
        field_bytes(mapping, "AdmissionInputs", "local_profile");
    input.candidate = field_bytes(mapping, "AdmissionInputs", "candidate");
    input.entrypoint_sha256 =
        field_string(mapping, "AdmissionInputs", "entrypoint_sha256");
    input.artifact_sha256 =
        field_string(mapping, "AdmissionInputs", "artifact_sha256");
    input.run_dir = field_string(mapping, "AdmissionInputs", "run_dir");
    input.profile_dir = field_string(mapping, "AdmissionInputs", "profile_dir");
    input.activation_start_uptime_us = field(
        mapping, "AdmissionInputs", "activation_start_uptime_us", unsigned64);
    return input;
  });
  r::PosixAdmissionStorage storage;
  auto result =
      take(r::admit_in_process(input, identity(), clock_now(), storage));
  Ref session(wrap(state(self).session, std::move(result.session))),
      manifest(bytes(result.manifest)), audit(bytes(result.audit));
  return tuple({session.release(), manifest.release(), audit.release()});
  CALL_END
}
FUNCTION(parse_consent) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"raw"});
  const auto c = t::Consent::parse(a.raw(0));
  if (!c) value_error("invalid_consent");
  Ref result(checked(PyList_New(0)));
  for (auto category : c->categories) {
    Ref v(text(t::label(category)));
    if (PyList_Append(result.p, v.p) < 0) throw PythonError{};
  }
  return result.release();
  CALL_END
}
FUNCTION(event_category) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"kind"});
  const auto kind = a.string(0);
  for (auto k :
       {t::Kind::RunStarted, t::Kind::EmitterStarted, t::Kind::Heartbeat,
        t::Kind::Progress, t::Kind::Metrics, t::Kind::Eval, t::Kind::Failure,
        t::Kind::GpuVisibility, t::Kind::GpuBinding, t::Kind::ProcessInterval,
        t::Kind::RunEnded, t::Kind::OutboxDrops}) {
    if (kind == t::label(k)) return text(t::label(t::category(k)));
  }
  value_error("invalid_telemetry");
  CALL_END
}
FUNCTION(check_registration) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"raw"});
  const auto p = t::Registration::parse(a.raw(0));
  if (!p) value_error("invalid_registration");
  const auto b = p->canonical_bytes();
  if (!b) value_error("invalid_registration");
  return bytes(*b);
  CALL_END
}
FUNCTION(check_outbox_health) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"raw"});
  const auto p = t::OutboxHealth::parse(a.raw(0));
  if (!p) value_error("invalid_outbox_health");
  const auto b = p->canonical_bytes();
  if (!b) value_error("invalid_outbox_health");
  return bytes(*b);
  CALL_END
}
FUNCTION(check_event) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"raw", "registration", "run_id"});
  // PyO3 extracts all arguments before entering the Rust body.
  const auto event_bytes = a.raw(0);
  const auto registration_bytes = a.raw(1);
  const auto run = a.string(2);
  const auto reg = t::Registration::parse(registration_bytes);
  if (!reg) value_error("invalid_registration");
  const auto id = akavion::protocol::UuidV4::parse(run);
  if (!id) value_error("invalid_run_id");
  const auto event = t::RunEvent::parse(event_bytes);
  if (!event) value_error("invalid_telemetry");
  const auto valid = event->validate_for_upload(*id, *reg);
  if (!valid) value_error(t::label(valid.error()));
  const auto b = event->canonical_bytes();
  if (!b) value_error("invalid_telemetry");
  return bytes(*b);
  CALL_END
}
FUNCTION(parse_selector) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"value"});
  const auto p =
      akavion::protocol::strategy::QualifiedStrategyName::parse(a.string(0));
  if (!p) value_error("invalid_strategy_reference");
  Ref org(text(p->org())), name(text(p->name())), version(number(p->version()));
  return tuple({org.release(), name.release(), version.release()});
  CALL_END
}
FUNCTION(gpu_key) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"secret", "device_uuid"});
  const auto secret = a.raw(0);
  const auto uuid = a.string(1);
  return text(take(r::gpu_key(
      {reinterpret_cast<const std::uint8_t*>(secret.data()), secret.size()},
      uuid)));
  CALL_END
}
FUNCTION(interval_union) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"spans"});
  auto spans = a.input([](PyObject* input) {
    if (PyUnicode_Check(input))
      error(PyExc_TypeError, "Can't extract `str` to `Vec`");
    if (!PySequence_Check(input)) downcast(input, "Sequence");
    const auto length = PySequence_Size(input);
    if (length < 0) PyErr_Clear();
    Ref iterator(checked(PyObject_GetIter(input)));
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    if (length > 0) spans.reserve(static_cast<std::size_t>(length));
    while (auto* next = PyIter_Next(iterator.p)) {
      Ref pair(next);
      if (!PyTuple_Check(pair.p)) downcast(pair.p, "PyTuple");
      if (PyTuple_Size(pair.p) != 2)
        value_error("expected tuple of length 2, but got tuple of length " +
                    std::to_string(PyTuple_Size(pair.p)));
      const auto start = unsigned64(PyTuple_GetItem(pair.p, 0));
      const auto end = unsigned64(PyTuple_GetItem(pair.p, 1));
      spans.emplace_back(start, end);
    }
    if (PyErr_Occurred()) throw PythonError{};
    return spans;
  });
  return number(take(r::interval_union(std::move(spans))));
  CALL_END
}
FUNCTION(session_begin) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"facts"});
  Borrow<r::Session> s(self);
  return reason(s->begin_json(a.string(0)));
  CALL_END
}
FUNCTION(session_step_begin) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"step"});
  Borrow<r::Session> s(self);
  return reason(s->step_begin(a.unsigned64(0)));
  CALL_END
}
FUNCTION(session_pre_optimizer) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"step"});
  Borrow<r::Session> s(self);
  return reason(s->pre_optimizer(a.unsigned64(0)));
  CALL_END
}
FUNCTION(session_step_end) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"step"});
  Borrow<r::Session> s(self);
  return reason(s->step_end(a.unsigned64(0)));
  CALL_END
}
FUNCTION(session_snapshot) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::Session> s(self);
  const auto [n, p] = s->snapshot();
  return tuple({number(n), boolean(p)});
  CALL_END
}
FUNCTION(session_strategy) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::Session, false> s(self);
  return text(s->strategy());
  CALL_END
}
FUNCTION(session_finalize) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"success", "reason", "metadata"});
  Borrow<r::Session> s(self);
  const auto success = a.bool_arg(0);
  const auto why = a.opt_string(1);
  const auto metadata = a.string(2);
  const auto result = s->finalize_json(success, why, metadata);
  return result ? tuple({text(*result), none()})
                : tuple({none(), text(result.error().code)});
  CALL_END
}
FUNCTION(session_write_record) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"path", "record"});
  Borrow<r::Session, false> s(self);
  const auto path = a.string(0);
  const auto record = a.string(1);
  r::PosixAdmissionStorage storage;
  return reason(r::write_record(*s, path, record, storage));
  CALL_END
}
PyObject* counters_new(PyTypeObject* type, PyObject* args,
                       PyObject* kwargs) noexcept {
  CALL_BEGIN Args a(api_name, args, kwargs, {});
  return wrap(reinterpret_cast<PyObject*>(type), r::Counters{});
  CALL_END
}
FUNCTION(counters_observe) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"step", "tokens", "samples"});
  Borrow<r::Counters> c(self);
  const auto step = a.unsigned64(0);
  const auto tokens = a.opt_uint(1);
  const auto samples = a.opt_uint(2);
  c->observe(step, tokens, samples);
  return none();
  CALL_END
}
FUNCTION(counters_phase) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"phase", "at_ns"});
  Borrow<r::Counters> c(self);
  const auto phase = a.string(0);
  const auto at = a.unsigned64(1);
  take(c->phase(phase, at));
  return none();
  CALL_END
}
FUNCTION(counters_take) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"at_ns"});
  Borrow<r::Counters> c(self);
  return map(c->take_phase_ns(a.unsigned64(0)));
  CALL_END
}
FUNCTION(counters_snapshot) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {});
  Borrow<r::Counters, false> c(self);
  const auto [step, tokens, samples] = c->snapshot();
  return tuple({number(step), optional(tokens), optional(samples)});
  CALL_END
}
PyObject* outbox_new(PyTypeObject* type, PyObject* args,
                     PyObject* kwargs) noexcept {
  CALL_BEGIN Args a(api_name, args, kwargs,
                    {"run_dir", "run_id", "registration"});
  const auto dir = a.string(0);
  const auto id = a.string(1);
  const auto registration = a.raw(2);
  return wrap(reinterpret_cast<PyObject*>(type),
              take(r::Outbox::open(dir, id, registration)));
  CALL_END
}
FUNCTION(outbox_allows) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"kind"});
  Borrow<r::Outbox, false> o(self);
  return boolean(take(o->allows_kind(a.string(0))));
  CALL_END
}
FUNCTION(outbox_next) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::Outbox, false> o(self);
  return number(take(o->next_seq()));
  CALL_END
}
FUNCTION(outbox_append) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {"raw"});
  Borrow<r::Outbox> o(self);
  return boolean(take(o->append(a.raw(0))));
  CALL_END
}
FUNCTION(outbox_begin) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"raw"});
  Borrow<r::Outbox> o(self);
  return wrap(type_state(self).ticket, take(o->begin_append(a.raw(0))));
  CALL_END
}
FUNCTION(outbox_finish) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {"ticket"});
  Borrow<r::Outbox> o(self);
  PyObject* argument = a.input([&](PyObject* value) {
    if (!PyObject_TypeCheck(
            value, reinterpret_cast<PyTypeObject*>(type_state(self).ticket)))
      downcast(value, "AppendTicket");
    return value;
  });
  Borrow<r::AppendTicket, false> ticket(argument);
  const auto result = take(o->finish_append(*ticket));
  return result ? boolean(*result) : none();
  CALL_END
}
FUNCTION(outbox_pending) {
  CALL_BEGIN

  Args a(api_name, args, kwargs, {});
  Borrow<r::Outbox> o(self);
  auto result = take(o->pending_ticket());
  return result ? wrap(type_state(self).ticket, std::move(*result)) : none();
  CALL_END
}
FUNCTION(outbox_drops) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::Outbox, false> o(self);
  return map(take(o->drops()));
  CALL_END
}
FUNCTION(outbox_health) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::Outbox, false> o(self);
  return bytes(take(o->health()));
  CALL_END
}
FUNCTION(ticket_fileno) {
  CALL_BEGIN
  Args a(api_name, args, kwargs, {});
  Borrow<r::AppendTicket, false> t(self);
  return checked(PyLong_FromLong(take(t->fileno())));
  CALL_END
}
PyObject* ticket_seq(PyObject* self, void*) noexcept {
  CALL_BEGIN Borrow<r::AppendTicket, false> t(self);
  return number(take(t->seq()));
  CALL_END
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// CPython's documented PyMethodDef callback casts. METH_VARARGS|KEYWORDS never
// calls these through the two-argument form; no C++ exception crosses a slot.
constexpr char doc_module_identity[] = "identity()\n--\n\n";
constexpr char doc_implementation[] = "implementation()\n--\n\n";
constexpr char doc_source_manifest[] = "source_manifest()\n--\n\n";
constexpr char doc_decide[] = "decide(facts)\n--\n\n";
constexpr char doc_admit[] =
    "admit(manifest, expected_manifest_sha256, request, response, profile, "
    "candidate)\n--\n\n";
constexpr char doc_live_session[] =
    "live_session(profile, contract, public_profile, candidate, "
    "strategy)\n--\n\n";
constexpr char doc_pilot_request[] = "pilot_request(input)\n--\n\n";
constexpr char doc_check_profile[] = "check_profile(local, candidate)\n--\n\n";
constexpr char doc_admit_in_process[] = "admit_in_process(input)\n--\n\n";
constexpr char doc_pilot_live_session[] =
    "pilot_live_session(local, candidate, contract, strategy, "
    "entrypoint_sha256, artifact_sha256)\n--\n\n";
constexpr char doc_check_live_arm[] =
    "check_live_arm(raw, worker_id, trial_id, native, profile, report)\n--\n\n";
constexpr char doc_parse_consent[] = "parse_consent(raw)\n--\n\n";
constexpr char doc_event_category[] = "event_category(kind)\n--\n\n";
constexpr char doc_check_registration[] = "check_registration(raw)\n--\n\n";
constexpr char doc_check_outbox_health[] = "check_outbox_health(raw)\n--\n\n";
constexpr char doc_check_event[] =
    "check_event(raw, registration, run_id)\n--\n\n";
constexpr char doc_parse_selector[] = "parse_selector(value)\n--\n\n";
constexpr char doc_local_strategy[] = "local_strategy(selector)\n--\n\n";
constexpr char doc_local_session[] =
    "local_session(selector, horizon, artifact_sha256)\n--\n\n";
constexpr char doc_gpu_key[] = "gpu_key(secret, device_uuid)\n--\n\n";
constexpr char doc_interval_union[] = "interval_union(spans)\n--\n\n";
constexpr char doc_session_begin[] = "begin($self, facts)\n--\n\n";
constexpr char doc_session_step_begin[] = "step_begin($self, step)\n--\n\n";
constexpr char doc_session_pre_optimizer[] =
    "pre_optimizer($self, step)\n--\n\n";
constexpr char doc_session_step_end[] = "step_end($self, step)\n--\n\n";
constexpr char doc_session_snapshot[] = "snapshot($self)\n--\n\n";
constexpr char doc_session_strategy[] = "strategy($self)\n--\n\n";
constexpr char doc_session_finalize[] =
    "finalize($self, success, reason, metadata)\n--\n\n";
constexpr char doc_session_write_record[] =
    "write_record($self, path, record)\n--\n\n";
constexpr char doc_counters_observe[] =
    "observe($self, step, tokens, samples)\n--\n\n";
constexpr char doc_counters_phase[] = "phase($self, phase, at_ns)\n--\n\n";
constexpr char doc_counters_take[] = "take_phase_ns($self, at_ns)\n--\n\n";
constexpr char doc_counters_snapshot[] = "snapshot($self)\n--\n\n";
constexpr char doc_outbox_allows[] = "allows_kind($self, kind)\n--\n\n";
constexpr char doc_outbox_next[] = "next_seq($self)\n--\n\n";
constexpr char doc_outbox_append[] = "append($self, raw)\n--\n\n";
constexpr char doc_outbox_begin[] = "begin_append($self, raw)\n--\n\n";
constexpr char doc_outbox_finish[] = "finish_append($self, ticket)\n--\n\n";
constexpr char doc_outbox_pending[] = "pending_ticket($self)\n--\n\n";
constexpr char doc_outbox_drops[] = "drops($self)\n--\n\n";
constexpr char doc_outbox_health[] = "health($self)\n--\n\n";
constexpr char doc_ticket_fileno[] = "fileno($self)\n--\n\n";
#define METHOD(name, fn)                                                  \
  {name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn)), \
   METH_VARARGS | METH_KEYWORDS, doc_##fn}
PyMethodDef functions[] = {METHOD("identity", module_identity),
                           METHOD("implementation", implementation),
                           METHOD("source_manifest", source_manifest),
                           METHOD("local_strategy", local_strategy),
                           METHOD("local_session", local_session),
                           METHOD("decide", decide),
                           METHOD("admit", admit),
                           METHOD("live_session", live_session),
                           METHOD("pilot_request", pilot_request),
                           METHOD("check_profile", check_profile),
                           METHOD("admit_in_process", admit_in_process),
                           METHOD("pilot_live_session", pilot_live_session),
                           METHOD("check_live_arm", check_live_arm),
                           METHOD("parse_consent", parse_consent),
                           METHOD("event_category", event_category),
                           METHOD("check_registration", check_registration),
                           METHOD("check_outbox_health", check_outbox_health),
                           METHOD("check_event", check_event),
                           METHOD("parse_selector", parse_selector),
                           METHOD("gpu_key", gpu_key),
                           METHOD("interval_union", interval_union),
                           {nullptr, nullptr, 0, nullptr}};
PyMethodDef session_methods[] = {METHOD("begin", session_begin),
                                 METHOD("step_begin", session_step_begin),
                                 METHOD("pre_optimizer", session_pre_optimizer),
                                 METHOD("step_end", session_step_end),
                                 METHOD("snapshot", session_snapshot),
                                 METHOD("strategy", session_strategy),
                                 METHOD("finalize", session_finalize),
                                 METHOD("write_record", session_write_record),
                                 {nullptr, nullptr, 0, nullptr}};
PyMethodDef counter_methods[] = {METHOD("observe", counters_observe),
                                 METHOD("phase", counters_phase),
                                 METHOD("take_phase_ns", counters_take),
                                 METHOD("snapshot", counters_snapshot),
                                 {nullptr, nullptr, 0, nullptr}};
PyMethodDef outbox_methods[] = {METHOD("allows_kind", outbox_allows),
                                METHOD("next_seq", outbox_next),
                                METHOD("append", outbox_append),
                                METHOD("begin_append", outbox_begin),
                                METHOD("finish_append", outbox_finish),
                                METHOD("pending_ticket", outbox_pending),
                                METHOD("drops", outbox_drops),
                                METHOD("health", outbox_health),
                                {nullptr, nullptr, 0, nullptr}};
PyMethodDef ticket_methods[] = {METHOD("fileno", ticket_fileno),
                                {nullptr, nullptr, 0, nullptr}};
PyGetSetDef ticket_getters[] = {{"seq", ticket_seq, nullptr, nullptr, nullptr},
                                {nullptr, nullptr, nullptr, nullptr, nullptr}};

template <class T>
PyObject* create_type(PyObject* module, const char* name, PyMethodDef* methods,
                      newfunc constructor, PyGetSetDef* getters = nullptr) {
  PyType_Slot slots[] = {
      {Py_tp_dealloc, reinterpret_cast<void*>(destroy<T>)},
      {Py_tp_new, reinterpret_cast<void*>(constructor)},
      {Py_tp_methods, methods},
      {Py_tp_getset, getters},
      {Py_tp_doc,
       const_cast<char*>(std::is_same_v<T, r::Counters> ? "Counters()\n--\n\n"
                         : std::is_same_v<T, r::Outbox>
                             ? "Outbox(run_dir, run_id, registration)\n--\n\n"
                             : nullptr)},
      {0, nullptr}};
  // Instances store no explicit Python references, weakrefs or instance dict;
  // subclassing is disabled. Module/type references are traversed below.
  PyType_Spec spec{name, static_cast<int>(sizeof(Object<T>)), 0,
                   Py_TPFLAGS_DEFAULT, slots};
  return checked(PyType_FromModuleAndSpec(module, &spec, nullptr));
}
int traverse(PyObject* module, visitproc visit, void* arg) {
  auto* s = static_cast<ModuleState*>(PyModule_GetState(module));
  Py_VISIT(s->session);
  Py_VISIT(s->counters);
  Py_VISIT(s->outbox);
  Py_VISIT(s->ticket);
  Py_VISIT(s->panic);
  return 0;
}
int clear(PyObject* module) {
  auto* s = static_cast<ModuleState*>(PyModule_GetState(module));
  PyObject* session = std::exchange(s->session, nullptr);
  if (session) Py_DecRef(session);
  PyObject* counters = std::exchange(s->counters, nullptr);
  if (counters) Py_DecRef(counters);
  PyObject* outbox = std::exchange(s->outbox, nullptr);
  if (outbox) Py_DecRef(outbox);
  PyObject* ticket = std::exchange(s->ticket, nullptr);
  if (ticket) Py_DecRef(ticket);
  PyObject* panic = std::exchange(s->panic, nullptr);
  if (panic) Py_DecRef(panic);
  return 0;
}
PyModuleDef definition = {PyModuleDef_HEAD_INIT,
#ifdef AKAVION_CPP_PACKAGE_MODULE
                          "_native",
                          "Akavion C++23 native admission and runtime control.",
#else
                          "_akavion_runtime_cpp",
                          "C++ runtime development module.",
#endif
                          sizeof(ModuleState),
                          functions,
                          nullptr,
                          traverse,
                          clear,
                          nullptr};
void main_interpreter_only() {
  // CPython's main interpreter has ID zero on the tested 3.11/3.12 targets.
  // Use only public stable C APIs, without importing private helper modules.
  const auto id = PyInterpreterState_GetID(PyInterpreterState_Get());
  if (id < 0) throw PythonError{};
  if (id != 0) error(PyExc_ImportError, "native_interpreter_unsupported");
}
}  // namespace
// CPython mandates PyInit_ followed by the actual underscore-prefixed module
// name.
#ifdef AKAVION_CPP_PACKAGE_MODULE
// NOLINTNEXTLINE(bugprone-reserved-identifier)
PyMODINIT_FUNC PyInit__native() {
#else
// NOLINTNEXTLINE(bugprone-reserved-identifier)
PyMODINIT_FUNC PyInit__akavion_runtime_cpp() {
#endif
  return boundary([]() -> PyObject* {
    main_interpreter_only();
    Ref module(checked(PyModule_Create(&definition)));
    auto& s = state(module.p);
#ifdef AKAVION_CPP_PACKAGE_MODULE
    s.panic = checked(PyErr_NewException("akavion_runtime.NativeThreadError",
                                         PyExc_BaseException, nullptr));
#else
    s.panic = checked(PyErr_NewException("pyo3_runtime.PanicException",
                                         PyExc_BaseException, nullptr));
#endif
    s.session =
        create_type<r::Session>(module.p, "akavion_runtime._native.Session",
                                session_methods, denied_new);
    s.counters =
        create_type<r::Counters>(module.p, "akavion_runtime._native.Counters",
                                 counter_methods, counters_new);
    s.outbox = create_type<r::Outbox>(
        module.p, "akavion_runtime._native.Outbox", outbox_methods, outbox_new);
    s.ticket = create_type<r::AppendTicket>(
        module.p, "akavion_runtime._native.AppendTicket", ticket_methods,
        denied_new, ticket_getters);
    for (const auto& [name, type] : {std::pair{"Session", s.session},
                                     {"Counters", s.counters},
                                     {"Outbox", s.outbox},
                                     {"AppendTicket", s.ticket}}) {
      if (PyModule_AddObjectRef(module.p, name, type) < 0) throw PythonError{};
    }
    return module.release();
  });
}
