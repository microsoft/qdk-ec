"""Check Rust target selection against CMake's selected compiler architecture."""

from pathlib import Path
import subprocess
import tempfile
import unittest


RUST_CMAKE = Path(__file__).resolve().parents[1] / "bindings/c/cmake/QodecRust.cmake"


class RustTargetTests(unittest.TestCase):
    def infer(self, **variables: str) -> subprocess.CompletedProcess[str]:
        script = (
            f'include("{RUST_CMAKE.as_posix()}")\n'
            "qodec_rust_target(target)\n"
            'message(STATUS "selected=${target}")\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.cmake"
            path.write_text(script, encoding="utf-8")
            return subprocess.run(
                ["cmake", *(f"-D{name}={value}" for name, value in variables.items()), "-P", str(path)],
                capture_output=True, text=True, check=False,
            )

    def test_rejects_non_x64_windows_targets_on_an_x64_host(self):
        for variable, architectures in (
            ("CMAKE_C_COMPILER_ARCHITECTURE_ID", ("X86", "ARM64")),
            ("CMAKE_VS_PLATFORM_NAME", ("Win32", "ARM64")),
        ):
            for architecture in architectures:
                with self.subTest(variable=variable, architecture=architecture):
                    result = self.infer(
                        CMAKE_SYSTEM_NAME="Windows", CMAKE_SYSTEM_PROCESSOR="AMD64",
                        MSVC="ON", **{variable: architecture},
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("QODEC_RUST_TARGET", result.stderr)

    def test_selected_x64_compiler_takes_precedence_over_host_and_generator(self):
        result = self.infer(
            CMAKE_SYSTEM_NAME="Windows", CMAKE_SYSTEM_PROCESSOR="ARM64", MSVC="ON",
            CMAKE_C_COMPILER_ARCHITECTURE_ID="x64", CMAKE_VS_PLATFORM_NAME="Win32",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("selected=x86_64-pc-windows-msvc", result.stdout)

    def test_explicit_target_overrides_inference(self):
        result = self.infer(
            CMAKE_SYSTEM_NAME="Windows", CMAKE_SYSTEM_PROCESSOR="AMD64", MSVC="ON",
            CMAKE_C_COMPILER_ARCHITECTURE_ID="ARM64",
            QODEC_RUST_TARGET="aarch64-pc-windows-msvc",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("selected=aarch64-pc-windows-msvc", result.stdout)


if __name__ == "__main__":
    unittest.main()
