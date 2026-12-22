"""Negative public ELF admission fixtures; actual Linux checks remain required."""
import unittest
from .manylinux import audit_customer_strings, audit_public_elf

HEADER = "Class: ELF64\nData: 2's complement, little endian\nType: DYN\nMachine: Advanced Micro Devices X86-64"
STACK = '  GNU_STACK 0x000000 0x0000000000000000 0x0000000000000000 0x000000 0x000000 RW 0x10'
DYNAMIC = '(NEEDED) Shared library: [libstdc++.so.6]\n(RUNPATH) Library runpath: [$ORIGIN]'


class PublicElf(unittest.TestCase):
    def test_supported_runtime(self):
        result = audit_public_elf('x@GLIBCXX_3.4.31 y@GLIBC_2.36 z@CXXABI_1.3.13', DYNAMIC, HEADER, '', STACK)
        self.assertEqual(result['needed'], ['libstdc++.so.6'])
        audit_public_elf('pthread_cond_wait@GLIBC_2.3.2 __xpg_strerror_r@GLIBC_2.3.4',
                         DYNAMIC, HEADER, '', STACK)
        audit_public_elf('x@GLIBC_2.3', DYNAMIC.replace('libstdc++.so.6', 'ld-linux-x86-64.so.2'),
                         HEADER, '', STACK)

    def test_unknown_private_newer_and_cpu_requirements_refuse(self):
        for symbol in ('x@OPENSSL_3.0.0', 'x@GLIBC_PRIVATE', 'x@GLIBC_2.39',
                       'x@GLIBCXX_3.4.34', 'x@CXXABI_1.3.15'):
            with self.subTest(symbol=symbol), self.assertRaises(ValueError):
                audit_public_elf(symbol, DYNAMIC, HEADER, '', STACK)
        for dynamic in (DYNAMIC.replace('$ORIGIN', '/private/build'),
                        DYNAMIC.replace('libstdc++.so.6', 'libpython3.12.so.1.0'),
                        DYNAMIC.replace('libstdc++.so.6', 'ld-linux-aarch64.so.1'),
                        DYNAMIC.replace('libstdc++.so.6', 'ld-arbitrary.so'),
                        DYNAMIC + '\n(TEXTREL)', DYNAMIC + '\n(FLAGS) TEXTREL BIND_NOW'):
            with self.subTest(dynamic=dynamic), self.assertRaises(ValueError):
                audit_public_elf('', dynamic, HEADER, '', STACK)
        with self.assertRaises(ValueError):
            audit_public_elf('', DYNAMIC, HEADER, 'x86 ISA needed: x86-64-v2', STACK)

    def test_wrong_target_refuses(self):
        with self.assertRaises(ValueError):
            audit_public_elf('', DYNAMIC, HEADER.replace('X86-64', 'AArch64'), '', STACK)

    def test_missing_or_executable_stack_refuses(self):
        for stack in ('', STACK.replace('RW', 'RWE'), STACK + '\n' + STACK):
            with self.subTest(stack=stack), self.assertRaisesRegex(ValueError, 'non_executable_stack'):
                audit_public_elf('', DYNAMIC, HEADER, '', stack)

    def test_private_paths_and_implementation_prose_refuse(self):
        prose = 'Proprietary mechanism description that must not enter compiled module documentation.'
        for raw in (b'/home/builder/sdk/file.py', b'/Users/builder/source.cpp',
                    b'/private/source/file.cpp', b'/private/compiler/clang', prose.encode()):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                audit_customer_strings(raw, '/private/source', '/private/compiler', [prose])
        audit_customer_strings(b'python/akavion/public_contract.py\0PyInit_public_contract',
                               '/private/source', '/private/compiler', [prose])
