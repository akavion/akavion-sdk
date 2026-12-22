"""Development-only C++ foundation; no production package or wire compatibility claim."""
from conan import ConanFile
from conan.tools.cmake import CMakeDeps, CMakeToolchain


class AkavionCppFoundation(ConanFile):
    settings = "os", "arch", "compiler", "build_type"

    options = {"python_probe": [True, False]}
    default_options = {
        "python_probe": False,
        "openssl/*:shared": False,
        "openssl/*:fPIC": True,
        "openssl/*:no_zlib": True,
        "openssl/*:no_fips": True,
        "openssl/*:fips_module_version": None,
        "openssl/*:no_apps": True,
        "openssl/*:no_autoload_config": True,
        "openssl/*:no_module": True,
        "openssl/*:no_dso": True,
        "openssl/*:no_engine": True,
        "openssl/*:no_legacy": True,
    }

    def requirements(self):
        self.requires("openssl/3.5.9#e9977d17028841f6971240542d1f7b11")
        self.requires("glaze/9.1.0#499f57f3bf67cbc8c8970420edb658a0")

        if self.options.python_probe:
            self.requires("nanobind/3.1.0#ddce13232d5071369030cb3d42a79b03")
            self.requires("tsl-robin-map/1.4.0#5589ce7c75f1036d5dde91b744817cd5")

    def generate(self):
        CMakeDeps(self).generate()
        toolchain = CMakeToolchain(self, generator="Ninja")
        toolchain.user_presets_path = False
        toolchain.generate()
