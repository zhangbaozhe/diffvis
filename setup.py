from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_MANAGED_CMAKE_OPTIONS = {
    "BUILD_TESTING",
    "CMAKE_CUDA_ARCHITECTURES",
    "DIFFVIS_BUILD_CUDA",
}


def _parse_flag(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be ON or OFF; got {value!r}")


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else _parse_flag(name, value)


def _cmake_definition(name: str, arguments: list[str]) -> str | None:
    value = None
    for argument in arguments:
        head, separator, candidate = argument.partition("=")
        if separator and (head == f"-D{name}" or head.startswith(f"-D{name}:")):
            value = candidate
    return value


def _cmake_flag(name: str, default: bool, arguments: list[str]) -> bool:
    value = _env_flag(name, default)
    cmake_value = _cmake_definition(name, arguments)
    return value if cmake_value is None else _parse_flag(name, cmake_value)


def _is_managed_cmake_option(argument: str) -> bool:
    return any(
        _cmake_definition(name, [argument]) is not None
        for name in _MANAGED_CMAKE_OPTIONS
    )


def _on_off(value: bool) -> str:
    return "ON" if value else "OFF"


def _detect_cuda_architectures() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "CUDA is enabled, but no GPU compute capability could be detected; "
            "set CMAKE_CUDA_ARCHITECTURES or explicitly disable DIFFVIS_BUILD_CUDA"
        ) from error

    architectures = set()
    for capability in result.stdout.splitlines():
        parts = capability.strip().split(".")
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            architectures.add(f"{int(parts[0])}{int(parts[1])}")
    if not architectures:
        raise RuntimeError(
            "CUDA is enabled, but no GPU compute capability could be detected; "
            "set CMAKE_CUDA_ARCHITECTURES or explicitly disable DIFFVIS_BUILD_CUDA"
        )
    return ";".join(sorted(architectures, key=int))


_EXTRA_CMAKE_ARGS = shlex.split(os.environ.get("CMAKE_ARGS", ""))
_DISTRIBUTION_BUILD = _env_flag("DIFFVIS_DISTRIBUTION_BUILD", False)
_CUDA_COMPILER = (
    os.environ.get("CUDACXX")
    or _cmake_definition("CMAKE_CUDA_COMPILER", _EXTRA_CMAKE_ARGS)
    or "nvcc"
)
_CUDA_DETECTED = shutil.which(_CUDA_COMPILER) is not None
_BUILD_CUDA = _cmake_flag("DIFFVIS_BUILD_CUDA", _CUDA_DETECTED, _EXTRA_CMAKE_ARGS)
if _BUILD_CUDA and not _CUDA_DETECTED:
    raise RuntimeError(
        "DIFFVIS_BUILD_CUDA is ON, but no CUDA compiler was found; "
        "set CUDACXX or CMAKE_CUDA_COMPILER, or explicitly disable DIFFVIS_BUILD_CUDA"
    )
_MARCH_NATIVE = _env_flag("DIFFVIS_CMAKE_MARCH_NATIVE", not _DISTRIBUTION_BUILD)
_CUDA_ARCHITECTURES = _cmake_definition("CMAKE_CUDA_ARCHITECTURES", _EXTRA_CMAKE_ARGS)
if (
    _BUILD_CUDA
    and _DISTRIBUTION_BUILD
    and (_CUDA_ARCHITECTURES is None or _CUDA_ARCHITECTURES.lower() == "native")
):
    raise RuntimeError(
        "distribution CUDA builds must set CMAKE_CUDA_ARCHITECTURES explicitly"
    )
if _BUILD_CUDA and (
    _CUDA_ARCHITECTURES is None or _CUDA_ARCHITECTURES.lower() == "native"
):
    _CUDA_ARCHITECTURES = _detect_cuda_architectures()


def _cmake_configure_args(cfg: str, output_dir: Path) -> list[str]:
    cmake_args = [
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir}",
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={output_dir}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DCMAKE_BUILD_TYPE={cfg}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DBUILD_TESTING=OFF",
        *(
            argument
            for argument in _EXTRA_CMAKE_ARGS
            if not _is_managed_cmake_option(argument)
        ),
        f"-DDIFFVIS_BUILD_CUDA={_on_off(_BUILD_CUDA)}",
    ]
    if (
        _MARCH_NATIVE
        and _cmake_definition("CMAKE_CXX_FLAGS", _EXTRA_CMAKE_ARGS) is None
    ):
        cmake_args.append("-DCMAKE_CXX_FLAGS=-march=native")
    if _BUILD_CUDA:
        cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={_CUDA_ARCHITECTURES}")
    return cmake_args


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str) -> None:
        super().__init__(name, sources=[])
        self.sourcedir = str(Path(sourcedir).resolve())


class CMakeBuild(build_ext):
    _build_lock = threading.Lock()
    _built_trees: set[tuple[str, ...]] = set()

    def build_extension(self, ext: Extension) -> None:
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        cfg = "Debug" if self.debug else "Release"
        source_key = Path(ext.sourcedir).parent.name
        build_temp = Path(self.build_temp).resolve() / source_key
        build_temp.mkdir(parents=True, exist_ok=True)
        cmake_output_dir = build_temp / "lib"

        cmake_args = _cmake_configure_args(cfg, cmake_output_dir)

        build_args = ["--config", cfg]
        if self.parallel:
            build_args.extend(["--parallel", str(self.parallel)])
        else:
            build_args.append("--parallel")

        build_key = (
            ext.sourcedir,
            cfg,
            str(build_temp),
            sys.executable,
            "\0".join(cmake_args),
        )
        with self._build_lock:
            if build_key not in self._built_trees:
                subprocess.run(
                    [
                        "cmake",
                        "-S",
                        ext.sourcedir,
                        "-B",
                        str(build_temp),
                        *cmake_args,
                    ],
                    check=True,
                )
                subprocess.run(
                    ["cmake", "--build", str(build_temp), *build_args],
                    check=True,
                )
                self._built_trees.add(build_key)

        extension_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        built_ext = cmake_output_dir / f"{ext.name.split('.')[-1]}{extension_suffix}"
        if not built_ext.is_file():
            raise FileNotFoundError(f"CMake did not produce {built_ext}")
        if built_ext.resolve() != ext_fullpath:
            ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_ext, ext_fullpath)


ext_modules: list[Extension] = []
if _BUILD_CUDA:
    ext_modules.append(
        CMakeExtension("diffvis._cuda._diffvis_cuda", "src/diffvis/_cuda/cpp")
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": CMakeBuild},
)
