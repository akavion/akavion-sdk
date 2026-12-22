"""Configure-only Debug/Release boundary regressions using audited dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--deps', type=Path, required=True)
    args = parser.parse_args()
    deps = args.deps.resolve(strict=True)
    cases = ['positive', 'direct-private', 'crypto-ssl', 'archive-aggregate', 'deps-private',
             'unknown-expression', 'link-option', 'system-headers', 'header-directory',
             'archive-location', 'config-remap', 'config-remap-empty', 'config-list',
             'generic-location', 'objects', 'interface-sources', 'link-depends', 'system-target',
             'release-location']
    observations = []
    with tempfile.TemporaryDirectory(prefix='akavion-release-boundary-') as temporary:
        for config in ['Debug', 'Release']:
            selected = cases + (['release-map-missing', 'release-map-empty',
                                 'release-map-multiple', 'release-map-wrong'] if config == 'Release' else [])
            for mode in selected:
                command = ['cmake', '-S', str(ROOT/'cpp/tests/crypto_boundary'),
                    '-B', str(Path(temporary)/(config+'-'+mode)), '-G', 'Ninja',
                    '-DCMAKE_TOOLCHAIN_FILE='+str(deps/'conan_toolchain.cmake'),
                    '-DCMAKE_BUILD_TYPE='+config, '-DMODE='+mode]
                if config == 'Release':
                    command += ['-DCMAKE_MAP_IMPORTED_CONFIG_RELEASE=Debug', '-DAKAVION_CPP_RELEASE_DEBUG_DEPS=ON']
                result = subprocess.run(command, capture_output=True, text=True)
                combined = result.stdout+result.stderr
                if mode == 'positive':
                    assert result.returncode == 0, (config, mode, combined)
                else:
                    diagnostic = ('Unreviewed customer Crypto link expression' if mode == 'unknown-expression'
                                  else 'Customer dependency boundary rejects')
                    assert result.returncode != 0 and diagnostic in combined, (config, mode, combined)
                observations.append(dict(configuration=config, mode=mode, returncode=result.returncode))
        # An unrelated Release build cannot silently opt into Debug artifacts.
        result = subprocess.run(['cmake', '-S', str(ROOT/'cpp/tests/crypto_boundary'),
            '-B', str(Path(temporary)/'release-no-approval'), '-G', 'Ninja',
            '-DCMAKE_TOOLCHAIN_FILE='+str(deps/'conan_toolchain.cmake'),
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_MAP_IMPORTED_CONFIG_RELEASE=Debug',
            '-DMODE=positive'], capture_output=True, text=True)
        assert result.returncode != 0 and 'Customer dependency boundary rejects' in result.stdout+result.stderr
        observations.append(dict(configuration='Release', mode='missing-explicit-build-policy', returncode=result.returncode))
    print(json.dumps(dict(scope='configure-only boundary regressions; no compiler or runtime parity claim',
                          cases=observations, passed=len(observations))))


if __name__ == '__main__':
    main()
