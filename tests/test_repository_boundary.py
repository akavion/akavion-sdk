"""Keep the standalone SDK source tree independent of private development trees."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositoryBoundary(unittest.TestCase):
    def test_only_public_native_components(self):
        names = {p.name for p in (ROOT / 'cpp').iterdir()}
        self.assertLessEqual(names, {'CMakeLists.txt', 'dependencies.json', 'cmake',
                                    'conan', 'protocol', 'runtime', 'tests'})
        for path in ('research', 'research_tracks', 'experiments', 'backend', 'verl'):
            self.assertFalse((ROOT / path).exists(), path)
        cmake = (ROOT / 'cpp/CMakeLists.txt').read_text()
        self.assertNotIn('add_subdirectory(private', cmake)
        self.assertNotIn('add_subdirectory(research', cmake)

    def test_python_payload_never_imports_private_packages(self):
        for package in ('akavion', 'akavion_runtime'):
            for path in (ROOT / 'python' / package).glob('*.py'):
                tree = ast.parse(path.read_bytes())
                for node in ast.walk(tree):
                    modules = ([n.name for n in node.names] if isinstance(node, ast.Import)
                               else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                    for name in modules:
                        self.assertNotIn(name.split('.')[0],
                                         {'research', 'research_tracks', 'experiments'}, str(path))

    def test_private_reprise_modules_are_never_extracted_or_distributed(self):
        import importlib.util
        module = ROOT / 'scripts/cpp_package/distribution.py'
        spec = importlib.util.spec_from_file_location('sdk_distribution_boundary', module)
        distribution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(distribution)
        for name in ('reprise', 'reprise_composed'):
            self.assertFalse((ROOT / 'python/akavion_runtime' / (name + '.py')).exists())
            self.assertNotIn('akavion_runtime/' + name + '.py', distribution.PUBLIC_MODULES)

    def test_source_has_no_embedded_binary_artifacts(self):
        for directory in ('python', 'cpp', 'scripts'):
            for path in (ROOT / directory).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    self.assertNotIn(path.suffix, {'.so', '.dll', '.dylib', '.a', '.whl'}, str(path))


if __name__ == '__main__':
    unittest.main()
