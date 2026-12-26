import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = ROOT / "backends" / "dcu"
SELECTOR = ROOT / "cmake" / "select_backend.cmake"
PIN = "c90338ceb2dc528816bf78c422f1f5483f2be1ae"


class HygonSourceBoundaryTests(unittest.TestCase):
    def test_framework_version_and_dependency_lock_agree(self):
        self.assertEqual(
            (ROOT / "third_party" / "InfiniTrain.version").read_text().strip(), PIN
        )
        lock = json.loads(
            (ROOT / "third_party" / "InfiniTrain.dependencies.json").read_text()
        )
        self.assertEqual(lock["framework_tag"], "v0.7.0")
        self.assertEqual(lock["framework_commit"], PIN)

    def test_cmake_backend_paths_belong_to_the_selected_provider(self):
        sources = list(PROVIDER.rglob("CMakeLists.txt"))
        sources.extend((PROVIDER / "cmake").glob("*.cmake"))
        for path in sources:
            with self.subTest(path=path.relative_to(ROOT)):
                names = re.findall(r"backends[/\\]([A-Za-z0-9_]+)", path.read_text())
                self.assertLessEqual(set(names), {"dcu"})

    def test_provider_library_discovery_uses_the_declared_sdk(self):
        text = (PROVIDER / "CMakeLists.txt").read_text()
        libraries = re.findall(r"^\s*_dcu_find_library\s*\(([^)]+)\)", text, re.M)
        self.assertCountEqual(
            [tuple(call.split()) for call in libraries],
            [
                ("DCU_RUNTIME_LIBRARY", "hip", "amdhip64", "hip_hcc"),
                ("DCU_BLAS_LIBRARY", "hipblas", "hipblas"),
                ("DCU_RCCL_LIBRARY", "rccl", "rccl"),
            ],
        )
        for finder in ("find_library", "find_path"):
            with self.subTest(finder=finder):
                calls = re.findall(rf"\b{finder}\s*\(([^)]+)\)", text, re.I)
                self.assertEqual(len(calls), 1)
                self.assertIn("NO_DEFAULT_PATH", calls[0].split())
                self.assertIn("NO_CMAKE_FIND_ROOT_PATH", calls[0].split())

    def test_provider_include_paths_are_local_or_declared_dependencies(self):
        external_roots = {
            "infini_train",
            "example",
            "tests",
            "gflags",
            "glog",
            "gtest",
            "hip",
            "hipblas",
            "hipcub",
        }
        standard_headers = {
            "algorithm",
            "array",
            "barrier",
            "bit",
            "chrono",
            "cmath",
            "cstddef",
            "cstdint",
            "cstdio",
            "cstdlib",
            "cstring",
            "exception",
            "filesystem",
            "format",
            "fstream",
            "functional",
            "initializer_list",
            "iomanip",
            "iostream",
            "limits",
            "map",
            "memory",
            "mutex",
            "numeric",
            "optional",
            "random",
            "sstream",
            "stddef.h",
            "stdexcept",
            "string",
            "string_view",
            "thread",
            "tuple",
            "type_traits",
            "unordered_map",
            "unordered_set",
            "utility",
            "vector",
        }
        include_directories = [
            PROVIDER / "include",
            PROVIDER / "src",
            PROVIDER / "examples",
            PROVIDER / "examples" / "fm9gv",
        ]
        for source in PROVIDER.rglob("*"):
            if source.suffix not in {".h", ".hpp", ".cc", ".cpp", ".hip", ".cuh"}:
                continue
            for match in re.finditer(
                r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]',
                source.read_text(),
                flags=re.MULTILINE,
            ):
                delimiter, name = match.groups()
                with self.subTest(source=source.relative_to(ROOT), include=name):
                    if name.split("/")[0] in external_roots:
                        continue
                    if name in {"rccl.h", "test_utils.h"}:
                        continue
                    if any(
                        (directory / name).is_file()
                        for directory in [source.parent, *include_directories]
                    ):
                        continue
                    self.assertTrue(delimiter == "<" and name in standard_headers)


class HygonCMakeSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidate = os.environ.get("CMAKE_COMMAND") or "cmake"
        cls.cmake = shutil.which(candidate)
        if cls.cmake is None and Path(candidate).is_file():
            cls.cmake = str(Path(candidate).resolve())
        if cls.cmake is None:
            raise unittest.SkipTest("CMake is required for the real selector tests")

    def check_sdk(
        self, sdk, *, environment=None, cached_root=None, library=None, arches=None
    ):
        pre_project = PROVIDER / "cmake" / "pre_project.cmake"
        driver = sdk.parent / "check-sdk.cmake"
        script = (
            "cmake_minimum_required(VERSION 3.28)\n"
            f"include([==[{pre_project.as_posix()}]==])\n"
        )
        if library is not None:
            script += f"_dcu_require_sdk_file(DCU_BLAS_LIBRARY [==[{library.as_posix()}]==])\n"
        command = [self.cmake, f"-DDCU_PATH={sdk.as_posix()}"]
        if arches is not None:
            initial, updated = arches
            command.append(f"-DDCU_ARCH={initial}")
            script += (
                f'set(DCU_ARCH [==[{updated}]==] CACHE STRING "" FORCE)\n'
                f"include([==[{pre_project.as_posix()}]==])\n"
            )
        driver.write_text(script, encoding="utf-8")
        if cached_root is not None:
            command.append(f"-DDCU_CONFIGURED_SDK_ROOT={cached_root.as_posix()}")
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
        ):
            env.pop(key, None)
        env.update(environment or {})
        return subprocess.run(
            [*command, "-P", str(driver)],
            cwd=sdk.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_reconfigure_requires_the_same_offload_architectures(self):
        with tempfile.TemporaryDirectory(prefix="hygon-sdk-") as tmp:
            sdk = Path(tmp) / "dtk"
            (sdk / "bin").mkdir(parents=True)
            (sdk / "bin" / "hipcc").touch()
            for arch in ("", "gfx936", "gfx906;gfx936"):
                with self.subTest(unchanged=arch):
                    result = self.check_sdk(sdk, arches=(arch, arch))
                    self.assertEqual(result.returncode, 0, result.stderr)
            for change in (("", "gfx936"), ("gfx936", ""), ("gfx936", "gfx906")):
                with self.subTest(change=change):
                    result = self.check_sdk(sdk, arches=change)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("DCU_ARCH", result.stderr)
                    self.assertIn("fresh build directory", result.stderr)

    def test_pre_project_rejects_mixed_sdk_paths(self):
        with tempfile.TemporaryDirectory(prefix="hygon-sdk-") as tmp:
            root = Path(tmp)
            sdk = root / "dtk-26.04.1"
            other = root / "dtk-26.10"
            (sdk / "bin").mkdir(parents=True)
            (sdk / "bin" / "hipcc").touch()
            (other / "include").mkdir(parents=True)
            valid = self.check_sdk(sdk, environment={"DTK_PATH": str(sdk)})
            self.assertEqual(valid.returncode, 0, valid.stderr)
            for key, path in (("DTK_PATH", other), ("CPATH", other / "include")):
                with self.subTest(variable=key):
                    result = self.check_sdk(sdk, environment={key: str(path)})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(key, result.stderr)
                    self.assertIn(other.name, result.stderr)

    @unittest.skipUnless(os.name == "posix", "Linux SDK symlink layout")
    def test_sdk_symlinks_and_cached_root(self):
        with tempfile.TemporaryDirectory(prefix="hygon-sdk-") as tmp:
            root = Path(tmp)
            first, second = root / "dtk-26.04.1", root / "dtk-26.10"
            for sdk in (first, second):
                (sdk / "bin").mkdir(parents=True)
                (sdk / "bin" / "hipcc").touch()
                (sdk / "lib").mkdir()
                (sdk / "lib" / "libhipblas.so.1").touch()
            alias = root / "dtk"
            alias.symlink_to(first, target_is_directory=True)
            lib = alias / "lib" / "libhipblas.so"
            lib.symlink_to("libhipblas.so.1")
            valid = self.check_sdk(alias, cached_root=first.resolve(), library=lib)
            self.assertEqual(valid.returncode, 0, valid.stderr)

            lib.unlink()
            lib.symlink_to(second / "lib" / "libhipblas.so.1")
            escaped = self.check_sdk(alias, library=lib)
            self.assertNotEqual(escaped.returncode, 0)
            self.assertIn("DCU_BLAS_LIBRARY", escaped.stderr)
            self.assertIn(second.name, escaped.stderr)

            alias.unlink()
            alias.symlink_to(second, target_is_directory=True)
            stale = self.check_sdk(alias, cached_root=first.resolve())
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn("configured with DTK", " ".join(stale.stderr.split()))

    def select(self, value=None, *, include_parent_twice=False):
        with tempfile.TemporaryDirectory(prefix="hygon-selector-") as temporary:
            folder = Path(temporary)
            report = folder / "selection.txt"
            reached = folder / "sdk-stage-reached.txt"
            driver = folder / "select.cmake"
            includes = f"include([==[{SELECTOR.as_posix()}]==])\n"
            if include_parent_twice:
                includes *= 2
            driver.write_text(
                includes
                + f"file(WRITE [==[{report.as_posix()}]==] "
                + '"backend=${INFINITRAIN_BACKEND}\\n'
                + 'directory=${INFINITRAIN_BACKEND_DIR}\\n")\n'
                + f'file(WRITE [==[{reached.as_posix()}]==] "reached")\n',
                encoding="utf-8",
            )
            command = [self.cmake]
            if value is not None:
                command.append("-DINFINITRAIN_BACKEND=" + value)
            command.extend(["-P", str(driver)])
            completed = subprocess.run(
                command,
                cwd=folder,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            values = {}
            if report.exists():
                values = dict(
                    row.split("=", 1) for row in report.read_text().splitlines() if row
                )
            return completed, values, reached.exists()

    def assert_selected(self, value=None, **kwargs):
        completed, values, reached = self.select(value, **kwargs)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(reached)
        self.assertEqual(values["backend"], "dcu")
        self.assertEqual(Path(values["directory"]).resolve(), PROVIDER.resolve())
        return values

    def test_provider_is_required(self):
        result, _, reached = self.select()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(reached)
        self.assertIn("INFINITRAIN_BACKEND is required", result.stderr)

    def test_maca_still_selects_its_own_provider(self):
        result, values, reached = self.select("MACA")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(reached)
        self.assertEqual(values["backend"], "maca")
        self.assertEqual(Path(values["directory"]).resolve(), ROOT / "backends/maca")

    def test_both_public_names_select_the_same_provider(self):
        for name in ("hygon", "dcu"):
            with self.subTest(name=name):
                self.assert_selected(name)

    def test_aliases_are_case_insensitive(self):
        for name in ("HYGON", "HyGoN", "DCU", "DcU"):
            with self.subTest(name=name):
                self.assert_selected(name)

    def test_selector_is_repeatable(self):
        self.assert_selected("hygon", include_parent_twice=True)

    def test_other_providers_and_path_injection_fail_before_sdk_stage(self):
        for name in (
            "other_backend",
            "../outside",
            "dcu/../../outside",
            "/tmp/provider",
            "C:/provider",
            "other_backend;dcu",
            "hygon\nset(ESCAPED TRUE)",
        ):
            with self.subTest(name=name):
                completed, values, reached = self.select(name)
                self.assertNotEqual(completed.returncode, 0)
                self.assertFalse(reached)
                self.assertFalse(values)
                self.assertTrue(completed.stderr.strip())


if __name__ == "__main__":
    unittest.main()
