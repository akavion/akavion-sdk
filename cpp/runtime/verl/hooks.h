#pragma once
#include <nanobind/nanobind.h>
namespace akavion::verl {
// Python-owned leases hold references only while the GIL is held. No C ABI,
// global C++ Python object, detached thread or cross-interpreter lease exists.
void register_hooks(nanobind::module_& module);
}  // namespace akavion::verl
