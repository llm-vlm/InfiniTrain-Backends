import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(
    os.name == "posix" and shutil.which("c++"), "requires a Linux host compiler"
)
class BackendConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.cmake = shutil.which(os.environ.get("CMAKE_COMMAND", "cmake"))
        if not self.cmake:
            self.skipTest("requires CMake 3.28+")
        folder = tempfile.TemporaryDirectory(prefix="backend-config-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.framework = self.root / "framework"
        self.header = self.framework / "infini_train/include/core/privateuse1_backend.h"
        self.header.parent.mkdir(parents=True)
        self.header.touch()
        (self.framework / "CMakeLists.txt").write_text(
            "add_library(infini_train INTERFACE)\n"
            "add_library(InfiniTrain::infini_train ALIAS infini_train)\n"
            'file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/links.txt" '
            'CONTENT "$<TARGET_PROPERTY:infini_train_backend_${INFINITRAIN_BACKEND},LINK_LIBRARIES>")\n'
        )

    def configure(self, name, provider, *args):
        env = os.environ.copy()
        for key in (
            "DTK_PATH",
            "ROCM_PATH",
            "HIP_PATH",
            "HIP_CLANG_PATH",
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
            "LD_LIBRARY_PATH",
            "CMAKE_PREFIX_PATH",
            "MACA_PATH",
            "CXXFLAGS",
            "CXX",
        ):
            env.pop(key, None)
        return subprocess.run(
            [
                self.cmake,
                "-S",
                ROOT,
                "-B",
                self.root / ("build-" + name),
                f"-DINFINITRAIN_BACKEND={provider}",
                f"-DINFINITRAIN_SOURCE_DIR={self.framework}",
                "-DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=OFF",
                "-DBUILD_TEST=OFF",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                f"-D{provider.upper()}_PATH={self.root/provider}",
                *args,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )

    def stub_sdk(self, provider):
        sdk = self.root / provider
        if provider == "maca":
            compiler = sdk / "mxgpu_llvm/bin/mxcc"
            libraries = ("mxomp", "mcruntime", "mcdnn", "mcblas", "mccl")
        else:
            compiler = sdk / "bin/hipcc"
            libraries = ("amdhip64", "hipblas", "rccl")
            for name in (
                "hip/hip_runtime.h",
                "hipblas/hipblas.h",
                "hipcub/hipcub.hpp",
                "rccl.h",
            ):
                header = sdk / "include" / name
                header.parent.mkdir(parents=True, exist_ok=True)
                header.touch()
        compiler.parent.mkdir(parents=True)
        compiler.write_text('#!/bin/sh\nexec c++ "$@"\n')
        compiler.chmod(0o755)
        (sdk / "lib").mkdir()
        for library in libraries:
            (sdk / "lib" / f"lib{library}.so").touch()

    def test_configure_only_selects_one_sdk(self):
        for provider, other, wanted, forbidden in [
            (
                "dcu",
                "maca",
                ("amdhip64", "hipblas", "rccl"),
                ("mcruntime", "mcblas", "mcdnn", "mccl"),
            ),
            (
                "maca",
                "dcu",
                ("mcruntime", "mcblas", "mcdnn", "mccl"),
                ("amdhip64", "hipblas", "rccl"),
            ),
        ]:
            with self.subTest(provider=provider):
                self.stub_sdk(provider)
                args = [
                    "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE",
                    "--trace-expand",
                    f"--trace-source={ROOT}/backends/{other}/cmake/pre_project.cmake",
                    f"--trace-source={ROOT}/backends/{other}/CMakeLists.txt",
                ]
                if provider == "dcu":
                    args += [
                        "-DDCU_HAS_CXX20_FORMAT=ON",
                        "-DINFINITRAIN_DCU_WITH_RCCL=ON",
                    ]
                result = self.configure(provider, provider, *args)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertNotIn(f"/backends/{other}/", result.stdout)
                build = self.root / ("build-" + provider)
                commands = (build / "compile_commands.json").read_text()
                self.assertIn(f"/backends/{provider}/", commands)
                self.assertNotIn(f"/backends/{other}/", commands)
                links = (build / "links.txt").read_text()
                for library in wanted:
                    self.assertIn(f"/{provider}/lib/lib{library}.so", links)
                for library in forbidden:
                    self.assertNotIn(f"lib{library}.so", links)
                switched = self.configure(provider, other)
                self.assertNotEqual(switched.returncode, 0)
                self.assertIn("fresh build directory", switched.stdout)
                shutil.rmtree(self.root / provider)

    def test_development_checkout_and_strict_pin(self):
        self.stub_sdk("maca")
        for args in (
            ["init"],
            ["add", "."],
            [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-m",
                "fixture",
            ],
        ):
            subprocess.run(
                ["git", *args], cwd=self.framework, check=True, capture_output=True
            )
        self.header.write_text("#pragma once\n")
        dev = self.configure("dev", "maca", "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE")
        self.assertEqual(dev.returncode, 0, dev.stdout)
        self.assertIn("tested revision", " ".join(dev.stdout.split()))
        strict = self.configure("strict", "maca", "-DINFINITRAIN_STRICT_PIN=ON")
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn(
            "does not match the fixed framework pin", " ".join(strict.stdout.split())
        )
        self.header.unlink()
        missing = self.configure("missing", "maca")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("PrivateUse1 extension API", missing.stdout)
