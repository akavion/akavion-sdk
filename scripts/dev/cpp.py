"""Canonical, resource-reserved development commands for the C++ foundation."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
APPROVED = {
    "glaze/9.1.0#499f57f3bf67cbc8c8970420edb658a0",
    "nanobind/3.1.0#ddce13232d5071369030cb3d42a79b03",
    "tsl-robin-map/1.4.0#5589ce7c75f1036d5dde91b744817cd5",
    "cmake/3.31.12#mise",
    "openssl/3.5.9#e9977d17028841f6971240542d1f7b11",
}


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], cwd=ROOT, check=True, **kwargs)


def tool_dir(name):
    return Path(run("mise", "where", name, capture_output=True, text=True).stdout.strip())


def reserve(*command):
    # Per-command estimate, not a change to the global MBX capacity/budgets.
    # One compiler at a time; the host pool still controls admission/pressure.
    run("mbx", "reserve", "--cpus", "1", "--memory", "1GiB", "--", *command)


def native_profile():
    names = {("Darwin", "arm64"): "macos-arm64",
             ("Linux", "x86_64"): "linux-x86_64",
             ("Linux", "aarch64"): "linux-arm64"}
    try:
        return names[(platform.system(), platform.machine())]
    except KeyError:
        raise ValueError("Unsupported native host; reviewed Conan profile required") from None


def audit_graph(path, profile_name=None, *, recipe_metadata=False, expected_python_probe=None):
    """Fail closed before installation and consumption.

    recipe_metadata permits only a missing compiled binary for reviewed target
    metadata inspection/bootstrap. It is never used by dependencies/configure.
    A null manifest revision is not permission to consume an unknown binary.
    """
    graph = json.loads(path.read_text())["graph"]
    if graph.get("error"):
        raise ValueError("Dependency graph contains a resolution error")
    manifest = json.loads((ROOT / "cpp/dependencies.json").read_text())
    profile_name = profile_name or native_profile()
    expected_settings = manifest["profiles"].get(profile_name)
    if expected_settings is None:
        raise ValueError("Unreviewed target profile: " + profile_name)
    consumers = 0
    refs = set()
    python_probe = None
    for node_id, node in graph["nodes"].items():
        ref = (node.get("ref") or "").split("%", 1)[0]
        if not ref:
            if str(node_id) != "0" or node.get("recipe") != "Consumer":
                raise ValueError("Only the root Consumer may have an empty dependency reference")
            consumers += 1
            if node.get("settings") != expected_settings:
                raise ValueError("Unreviewed Consumer target configuration")
            options = node.get("options")
            if options not in ({"python_probe": "True"}, {"python_probe": "False"}):
                raise ValueError("Unreviewed Consumer options")
            python_probe = options["python_probe"] == "True"
            if expected_python_probe is not None and python_probe != expected_python_probe:
                raise ValueError("Dependency graph changed the requested Consumer options")
            continue
        if node.get("recipe") == "Consumer":
            raise ValueError("Unexpected non-root Consumer in dependency graph")
        if ref not in APPROVED:
            raise ValueError(f"Dependency requires approval: {ref}")
        if ref in refs:
            raise ValueError(f"Duplicate dependency reference: {ref}")
        refs.add(ref)
        if ref == "cmake/3.31.12#mise":
            if (node.get("recipe") != "Platform" or node.get("context") != "build" or
                    node.get("prev") is not None or node.get("settings") != {} or
                    node.get("options") != {}):
                raise ValueError("CMake must remain the pinned Mise platform tool")
            continue
        expected = manifest["packages"][ref]
        if node.get("options") != expected["options"]:
            raise ValueError(f"Unreviewed dependency options: {ref}")
        if node.get("context") != "host":
            raise ValueError(f"Unreviewed dependency context: {ref}")
        if "targets" in expected:
            expected = expected["targets"][profile_name]
            if node.get("settings") != expected["settings"]:
                raise ValueError(f"Unreviewed dependency target configuration: {ref}")
            if node.get("dependencies") != {}:
                raise ValueError(f"Unreviewed compiled dependency transitives: {ref}")
        elif node.get("settings") != expected_settings:
            raise ValueError(f"Unreviewed dependency target configuration: {ref}")
        if node.get("package_id") != expected["package_id"]:
            raise ValueError(f"Unreviewed binary package identity: {ref}")
        if (recipe_metadata and "settings" in expected and node.get("prev") is None and
                node.get("binary") in {"Missing", "Build"}):
            continue
        if not expected["package_revision"] or node.get("prev") != expected["package_revision"]:
            raise ValueError(f"Unreviewed binary package revision: {ref}")
    if consumers != 1:
        raise ValueError("Dependency graph must contain exactly one root Consumer")
    required = {ref for ref in APPROVED if python_probe or
                not ref.startswith(("nanobind/", "tsl-robin-map/"))}
    if refs != required:
        raise ValueError("Dependency graph does not match the reviewed package closure")


def dependencies(python_probe=False):
    profile_name = native_profile()
    directory = ROOT / "build/cpp" / ("python" if python_probe else "native") / "conan"
    directory.mkdir(parents=True, exist_ok=True)
    profile = ROOT / "cpp/conan/profiles" / profile_name
    suffix = "-python" if python_probe else ""
    lock = ROOT / "cpp/conan/locks" / f"{profile_name}{suffix}.lock"
    common = [".", "-pr:b", str(profile), "-pr:h", str(profile), "--lockfile", str(lock)]
    if python_probe:
        common += ["-o", "&:python_probe=True"]
    graph = directory / "graph.json"
    run("conan", "graph", "info", *common, "--format=json", "--out-file", graph)
    audit_graph(graph, profile_name, expected_python_probe=python_probe)  # Inspect entire locked build/host graph before installation.
    installed_graph = directory / "installed-graph.json"
    run("conan", "install", *common, "-of", directory, "--build=never",
        "--format=json", "--out-file", installed_graph)
    # Install resolves independently of graph info. Recheck before CMake can
    # consume generated files or a different cached/downloaded package binary.
    audit_graph(installed_graph, profile_name, expected_python_probe=python_probe)


def configure(preset, python_executable=None, directory=None):
    dependencies()
    command = ["cmake", "--preset", preset]
    if python_executable:
        include = run(python_executable, "-I", "-c", "import sysconfig; print(sysconfig.get_path('include'))",
                      capture_output=True, text=True).stdout.strip()
        command += ["-U_Python*", "-UPython_*", f"-DPython_EXECUTABLE={python_executable}",
                    f"-DPython_INCLUDE_DIR={include}"]
    if directory:
        command += ["-B", str(directory)]
    reserve(*command)


def build(preset, directory=None, targets=None):
    selection = [str(directory)] if directory else ["--preset", preset]
    target_selection = ["--target", *targets] if targets else []
    reserve("cmake", "--build", *selection, *target_selection, "--parallel", "1")


def test(preset, directory=None):
    selection = ["--test-dir", str(directory), "--output-on-failure"] if directory else ["--preset", preset]
    reserve("ctest", *selection, "--no-tests=error", "--parallel", "1")


def sources():
    return sorted(p for p in (ROOT / "cpp").rglob("*")
                  if p.is_file() and p.suffix in {".cc", ".h"})


def lint_entries():
    """Merge configured variants and refuse silent project-source omissions."""
    build_root = ROOT / "build/cpp"
    databases = [build_root / name / "compile_commands.json" for name in ("native", "python")]
    databases.extend(p for p in sorted(build_root.glob("*/compile_commands.json"))
                     if p not in databases)
    selected = {}
    for database in databases:
        if not database.is_file():
            continue
        for entry in json.loads(database.read_text()):
            directory = (ROOT / entry["directory"]).resolve()
            source = (directory / entry["file"]).resolve()
            if source.is_relative_to((ROOT / "cpp").resolve()) and source.suffix == ".cc":
                selected.setdefault(source, database)
    if not selected:
        raise ValueError("No project translation units found; run the relevant cpp configure/check tasks")
    # This standalone runtime-startup diagnostic is compiled directly rather
    # than declared as a CMake target. All other project .cc files need a DB.
    excluded = {(ROOT / "cpp/tests/sanitizer_startup.cc").resolve()}
    expected = {p.resolve() for p in sources() if p.suffix == ".cc"} - excluded
    missing = expected - selected.keys()
    if missing:
        names = ", ".join(str(p.relative_to(ROOT)) for p in sorted(missing))
        raise ValueError("Static-analysis coverage incomplete; configure the relevant variants: " + names)
    return sorted(selected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["deps", "configure", "build", "test", "check",
                                          "sanitize", "fmt", "fmt:check", "lint",
                                          "cross-diagnose", "sanitizer-startup"])
    parser.add_argument("--target", action="append", help="Build only this configured CMake target; repeat to select several")
    parser.add_argument("--preset", choices=["cpp-dev"],
                        help="Explicit existing build preset; build action only")
    args = parser.parse_args()
    if args.preset and args.action != "build":
        parser.error("--preset is only supported by the build action")
    if args.target and args.action != "build":
        parser.error("--target is only supported by the build action")
    os.environ["PATH"] = str(tool_dir("conda:clangxx") / "bin") + os.pathsep + os.environ["PATH"]
    preset = "cpp-dev"
    if args.action == "deps":
        dependencies()
    elif args.action == "configure":
        configure(preset)
    elif args.action == "build":
        preset = args.preset or preset
        build(preset, targets=args.target)
    elif args.action == "test":
        test(preset)
    elif args.action in {"check", "sanitize"}:
        preset = {"check": "cpp-dev", "sanitize": "cpp-sanitize"}[args.action]
        directory = None
        configure(preset)
        build(preset, directory)
        test(preset, directory)
    elif args.action in {"fmt", "fmt:check"}:
        formatter = tool_dir("conda:clang-tools") / "bin/clang-format"
        flags = ["-i"] if args.action == "fmt" else ["--dry-run", "--Werror"]
        run(formatter, *flags, *sources())
    elif args.action == "lint":
        tidy = tool_dir("conda:clang-tools") / "bin/clang-tidy"
        entries = lint_entries()
        print(f"Lint coverage: {len(entries)} project translation units", flush=True)
        for source, database in entries:
            reserve(tidy, source, "-p", database.parent,
                    "--extra-arg=-resource-dir=" + str(tool_dir("conda:clangxx") / "lib/clang/21"))
    elif args.action == "sanitizer-startup":
        directory = ROOT / "build/cpp/sanitizer-startup"
        directory.mkdir(parents=True, exist_ok=True)
        binary = directory / "empty-main"
        reserve("clang++", "-std=c++23", "-fsanitize=address,undefined",
                ROOT / "cpp/tests/sanitizer_startup.cc", "-o", binary)
        # Python owns this single child and kills/reaps it on timeout. The
        # reservation encloses the watchdog so a hang cannot retain pool capacity.
        reserve(sys.executable, "-I", "-c",
                "import subprocess,sys; subprocess.run([sys.argv[1]], check=True, timeout=5)", binary)
    elif args.action == "cross-diagnose":
        sysroot = os.environ.get("AKAVION_LINUX_SYSROOT")
        if not sysroot or not Path(sysroot).is_dir():
            raise ValueError("Linux cross-build pending: set AKAVION_LINUX_SYSROOT to a reviewed "
                             "target sysroot with C++23 headers, libc/start files and runtime libraries; "
                             "profiles alone do not provide these. See docs/development.md#cross-compilation.")
        print("Sysroot directory exists; link/runtime compatibility still needs validation: " + sysroot)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
