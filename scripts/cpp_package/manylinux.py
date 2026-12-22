"""Conservative public ELF gate for the existing Ubuntu 24.04 native target.

This is not a general wheel repairer. It allows only the SDK's system runtime
dependencies and a strict subset of PyPA's manylinux_2_39 x86_64 symbol policy.
Unknown namespaces, private versions and upgraded CPU ISA requirements refuse.
https://github.com/pypa/auditwheel/blob/main/src/auditwheel/policy/manylinux-policy.json
The exact x86_64 ELF loader follows auditwheel's loader exclusion in
https://github.com/pypa/auditwheel/blob/main/src/auditwheel/policy/__init__.py
"""
import re

PUBLIC_TAG = 'cp312-cp312-manylinux_2_39_x86_64'
# Do not generalize the loader entry to arbitrary ld-* names or architectures.
SYSTEM_LIBRARIES = frozenset({'libc.so.6', 'libm.so.6', 'libstdc++.so.6',
    'libgcc_s.so.1', 'libpthread.so.0', 'libdl.so.2', 'librt.so.1', 'libutil.so.1',
    'libresolv.so.2', 'ld-linux-x86-64.so.2'})
VERSIONS = {
    'GLIBC': {'2.2.5', '2.2.6', '2.3.2', '2.3.3', '2.3.4', *('2.' + str(i) for i in range(3, 19)),
              *('2.' + str(i) for i in range(22, 37))},
    'GLIBCXX': {'3.4', *('3.4.' + str(i) for i in range(1, 32))},
    'CXXABI': {'1.3', *('1.3.' + str(i) for i in range(1, 14))},
    'GCC': {'3.0', '3.3', '3.3.1', '3.4', '3.4.2', '3.4.4', '4.0.0',
            '4.2.0', '4.3.0', '4.7.0', '4.8.0', '7.0.0', '12.0.0', '13.0.0', '14.0.0'},
}


def audit_customer_strings(raw, source_root, compiler_root, docstrings=()):
    forbidden = (b'/home/', b'/Users/', b'/root/', str(source_root).encode(),
                 str(compiler_root).encode())
    if any(path and path in raw for path in forbidden):
        raise ValueError('customer_module_contains_private_build_path')
    if any(len(value) >= 64 and value.encode() in raw for value in docstrings):
        raise ValueError('customer_module_contains_implementation_docstring')
    return dict(private_build_paths=False, plaintext_implementation_docstrings=False,
                docstring_policy='Cython -D; compressed string contents are not inferred by this scan')


def audit_public_elf(symbols, dynamic, header, notes, program_headers):
    if ('ELF64' not in header or "2's complement, little endian" not in header
            or 'Advanced Micro Devices X86-64' not in header
            or not re.search(r'Type:\s+DYN\b', header)):
        raise ValueError('public_module_requires_x86_64_elf64')
    needed = re.findall(r'\(NEEDED\).*?\[(.*?)\]', dynamic)
    if not needed or any(name not in SYSTEM_LIBRARIES for name in needed):
        raise ValueError('public_module_unapproved_dynamic_dependency')
    paths = re.findall(r'\((?:RUNPATH|RPATH)\).*?\[(.*?)\]', dynamic)
    if paths != ['$ORIGIN']:
        raise ValueError('public_module_runtime_path_invalid')
    stacks = [line.split() for line in program_headers.splitlines()
              if line.split() and line.split()[0] == 'GNU_STACK']
    if len(stacks) != 1 or len(stacks[0]) < 8 or ''.join(stacks[0][6:-1]) != 'RW':
        raise ValueError('public_module_requires_non_executable_stack')
    if re.search(r'\bTEXTREL\b', dynamic) or re.search(r'x86 ISA needed:.*x86-64-v[234]', notes):
        raise ValueError('public_module_cpu_or_relocation_requirement')
    required = {}
    for token in re.findall(r'@([A-Za-z][A-Za-z0-9_]*_[A-Za-z0-9_.]+)', symbols):
        namespace, _, version = token.partition('_')
        if namespace not in VERSIONS or version not in VERSIONS[namespace]:
            raise ValueError('public_module_unapproved_symbol_version')
        required.setdefault(namespace, set()).add(version)
    return dict(policy='akavion.manylinux_2_39.conservative.v1', gnu_stack='RW',
                isa_scope='GNU notes reject declared upgrades; baseline requires pinned build flags',
                needed=sorted(needed), required_versions={k: sorted(v) for k, v in required.items()})
