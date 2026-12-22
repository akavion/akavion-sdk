// Actual-Rust test launcher: the preserved non-wheel Cargo cdylib links
// libpython explicitly. A statically embedded standalone Python executable
// would create a second interpreter runtime when loading it.
#define Py_LIMITED_API 0x030B0000
#include <Python.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) try {
  if (argc < 2) return 2;
  std::ifstream file(argv[1]);
  if (!file) return 2;
  const std::string script{std::istreambuf_iterator<char>(file), {}};
  Py_Initialize();
  PyObject* arguments = PyList_New(0);
  if (!arguments) {
    PyErr_Print();
    return 1;
  }
  for (int i = 1; i < argc; ++i) {
    PyObject* value = PyUnicode_DecodeFSDefault(argv[i]);
    if (!value || PyList_Append(arguments, value) < 0) {
      if (value) Py_DecRef(value);
      Py_DecRef(arguments);
      PyErr_Print();
      return 1;
    }
    Py_DecRef(value);
  }
  if (PySys_SetObject("argv", arguments) < 0) {
    Py_DecRef(arguments);
    PyErr_Print();
    return 1;
  }
  Py_DecRef(arguments);
  PyObject* main =
      PyImport_AddModule("__main__");  // Borrowed from interpreter.
  PyObject* globals = main ? PyModule_GetDict(main) : nullptr;
  PyObject* code =
      globals ? Py_CompileString(script.c_str(), argv[1], Py_file_input)
              : nullptr;
  PyObject* result = code ? PyEval_EvalCode(code, globals, globals) : nullptr;
  if (code) Py_DecRef(code);
  const bool ok = result != nullptr;
  if (result) Py_DecRef(result);
  if (!ok) PyErr_Print();
  const int finalized = Py_FinalizeEx();
  return ok && finalized == 0 ? 0 : 1;
}

catch (...) {
  std::cerr << "reference_host_failure\n";
  return 1;
}
