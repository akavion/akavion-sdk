"""Run focused release tests with an explicitly selected compatibility interpreter."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--python', default=sys.executable, help='Existing interpreter; never installs one')
    options = parser.parse_args()
    subprocess.run([options.python, '-m', 'unittest', 'scripts.cpp_package.test_distribution',
                    'scripts.cpp_package.test_default_telemetry',
                    'scripts.cpp_package.test_dashboard_gate',
                    'scripts.cpp_package.test_release_review',
                    'scripts.cpp_package.test_telemetry_config',
                    'scripts.cpp_package.test_release_artifacts',
                    'scripts.cpp_package.test_credentials', 'scripts.cpp_package.test_token_usage',
                    'scripts.cpp_package.test_generation_usage', 'scripts.cpp_package.test_manylinux',
                    'scripts.cpp_package.test_owner_usage', 'scripts.cpp_package.test_compiled',
                    'scripts.cpp_package.test_engine_usage', 'scripts.cpp_package.test_verl_usage',
                    'scripts.cpp_package.test_default_optimization'],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    subprocess.run([options.python, '-m', 'unittest', 'discover', '-s', 'tests'],
                   cwd=Path(__file__).resolve().parents[2], check=True)


if __name__ == '__main__':
    main()
