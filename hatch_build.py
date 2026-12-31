"""Hatchling build hook compiling Mostra's Mojo CPython extension (`mojo_mostra.so`)."""

import os
import platform
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import override

from hatchling.builders.config import BuilderConfig
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import sys_tags

_MACOSX_TAG_RE = re.compile(r"^macosx_(\d+)_(\d+)_")


def _detect_platform_tag() -> str:
    """Detect target wheel platform tag from Modular metadata or active host.

    Returns
    -------
    str
        Wheel platform tag matching the Modular runtime or active Python host.

    Raises
    ------
    RuntimeError
        If no suitable CPython platform tag can be determined.
    """
    for dist_name in ("mojo-compiler", "mojo", "max-core"):
        try:
            wheel_text = distribution(dist_name).read_text("WHEEL")
        except PackageNotFoundError:
            continue
        if wheel_text is None:
            continue
        platform_tags = {
            line.partition(":")[2].strip().split("-", maxsplit=2)[2]
            for line in wheel_text.splitlines()
            if line.startswith("Tag:")
        }
        if len(platform_tags) == 1 and "any" not in platform_tags:
            return next(iter(platform_tags))

    # Fallback for conda/pixi installs where mojo-compiler is a conda package
    host_tag = next(
        (
            tag.platform
            for tag in sys_tags()
            if tag.interpreter.startswith("cp")
            and tag.abi.startswith("cp")
            and tag.platform != "any"
        ),
        None,
    )
    if host_tag is None:
        msg = "Could not determine platform wheel tag"
        raise RuntimeError(msg)
    return host_tag


def _has_max_gpu_support() -> bool:
    """Return True if MAX Mojo GPU libraries are installed in the build environment.

    Returns
    -------
    bool
        True when MAX GPU libraries (`max.mojoc` or MAX wheels) are available.
    """
    for dist_name in ("max-mojo-libs", "max-core", "max"):
        try:
            distribution(dist_name)
        except PackageNotFoundError:
            continue
        else:
            return True

    mojo_bin = shutil.which("mojo")
    if mojo_bin is not None:
        conda_max = (
            Path(mojo_bin).resolve().parent.parent / "lib" / "mojo" / "max.mojoc"
        )
        if conda_max.is_file():
            return True
    return False


def _portable_target_flags() -> list[str]:
    """Return portable baseline CPU flags for non-editable wheel builds.

    Returns
    -------
    list[str]
        Target CPU / feature flags for the current OS and architecture.
    """
    arch = platform.machine().lower()
    if sys.platform == "darwin" and arch in {"arm64", "aarch64"}:
        return ["--target-cpu", "apple-m1"]
    if sys.platform.startswith("linux") and arch in {"x86_64", "amd64"}:
        return ["--target-cpu", "x86-64-v3"]
    if sys.platform.startswith("linux") and arch in {"aarch64", "arm64"}:
        return ["--target-cpu", "generic", "--target-features", "+neon"]
    return []


def _resolve_target_flags(version: str) -> list[str]:
    """Return portable `--target-cpu` / `--target-features` flags for wheel builds.

    Editable builds target the host CPU by default unless overridden via
    `MOSTRA_TARGET_CPU` / `MOSTRA_TARGET_FEATURES`. Standard wheel builds default
    to portable baselines so CI wheels do not SIGILL on older CPUs.
    Set `MOSTRA_TARGET_CPU=native` to opt out and target the host CPU.

    Returns
    -------
    list[str]
        CLI flags to pass to `mojo build`.
    """
    env_cpu = os.environ.get("MOSTRA_TARGET_CPU", "").strip()
    env_features = os.environ.get("MOSTRA_TARGET_FEATURES", "").strip()

    if env_cpu.lower() == "native":
        return []
    if env_cpu or env_features:
        flags: list[str] = []
        if env_cpu:
            flags.extend(["--target-cpu", env_cpu])
        if env_features:
            flags.extend(["--target-features", env_features])
        return flags
    if version == "editable":
        return []
    return _portable_target_flags()


def _build_env(platform_tag: str) -> dict[str, str]:
    """Prepare subprocess environment for `mojo build`.

    Returns
    -------
    dict[str, str]
        Environment mapping with `MACOSX_DEPLOYMENT_TARGET` set when needed.
    """
    env = os.environ.copy()
    if sys.platform == "darwin" and "MACOSX_DEPLOYMENT_TARGET" not in env:
        match = _MACOSX_TAG_RE.match(platform_tag)
        if match is not None:
            env["MACOSX_DEPLOYMENT_TARGET"] = f"{match.group(1)}.{match.group(2)}"
    return env


def _extract_darwin_rpaths(otool_stdout: str, runtime_rpath: str) -> list[str]:
    """Extract non-portable LC_RPATH entries from `otool -l` output.

    Returns
    -------
    list[str]
        Absolute or build-host RPATH strings that differ from `runtime_rpath`.
    """
    lines = otool_stdout.splitlines()
    rpaths_to_delete: list[str] = []
    for idx, line in enumerate(lines):
        if "cmd LC_RPATH" not in line:
            continue
        for sub in lines[idx + 1 : idx + 5]:
            stripped = sub.strip()
            if not stripped.startswith("path "):
                continue
            rpath = stripped.removeprefix("path ").split(" (offset", maxsplit=1)[0]
            if rpath != runtime_rpath:
                rpaths_to_delete.append(rpath)
            break
    return rpaths_to_delete


def _sanitize_rpaths(output: Path, runtime_rpath: str) -> None:
    """Remove absolute build-host RPATHs embedded by `mojo build` for wheel builds."""
    if sys.platform == "darwin":
        otool = shutil.which("otool")
        install_name_tool = shutil.which("install_name_tool")
        if otool is None or install_name_tool is None:
            return
        proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [otool, "-l", str(output)],
            capture_output=True,
            text=True,
            check=True,
        )
        for rpath in _extract_darwin_rpaths(proc.stdout, runtime_rpath):
            subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [install_name_tool, "-delete_rpath", rpath, str(output)],
                check=True,
            )
    elif sys.platform.startswith("linux"):
        patchelf = shutil.which("patchelf")
        if patchelf is not None:
            subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [patchelf, "--set-rpath", runtime_rpath, str(output)],
                check=True,
            )


class CustomBuildHook(BuildHookInterface[BuilderConfig]):
    _build_tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    @override
    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        if self.target_name == "sdist":
            return

        platform_tag = _detect_platform_tag()

        # `mojo_mostra.so` resolves all CPython symbols dynamically at load time
        # (zero libpython linkage) and implements a dual-ABI shim covering both
        # GIL and PEP 703 free-threaded builds (3.13+ / 3.13t+), matching
        # `mojo-compiler`'s `py3-none-<platform>` wheel convention.
        build_data["tag"] = f"py3-none-{platform_tag}"
        build_data["pure_python"] = False

        project_root = Path(self.root)
        source = project_root / "python" / "src" / "interop" / "python_cpu_interop.mojo"
        if not source.is_file():
            msg = f"Mojo source file not found: {source}"
            raise FileNotFoundError(msg)

        gpu_source = (
            project_root / "python" / "src" / "interop" / "python_gpu_interop.mojo"
        )
        use_gpu_entry = _has_max_gpu_support() and gpu_source.is_file()

        if version == "editable":
            output = project_root / "python" / "src" / "mostra" / "mojo_mostra.so"
            output.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._build_tmp_dir = tempfile.TemporaryDirectory(prefix="mostra_wheel_")
            output = Path(self._build_tmp_dir.name) / "mojo_mostra.so"

        runtime_rpath = (
            "@loader_path/../modular/lib"
            if sys.platform == "darwin"
            else "$ORIGIN/../modular/lib"
        )
        target_flags = _resolve_target_flags(version)
        env = _build_env(platform_tag)

        entry = gpu_source if use_gpu_entry else source
        cmd = [
            "mojo",
            "build",
            "--optimization-level",
            "3",
            *target_flags,
            "-I",
            str(project_root / "src"),
            "-I",
            str(project_root / "python" / "src" / "interop"),
            str(entry),
            "--emit",
            "shared-lib",
            "-o",
            str(output),
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            runtime_rpath,
        ]
        if sys.platform == "darwin":
            cmd.extend([
                "-Xlinker",
                "-install_name",
                "-Xlinker",
                "@rpath/mojo_mostra.so",
            ])

        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            cmd,
            cwd=project_root,
            env=env,
            check=True,
        )

        if version != "editable":
            _sanitize_rpaths(output, runtime_rpath)

        force_include = build_data.setdefault("force_include", {})
        if isinstance(force_include, dict):
            force_include[str(output)] = "mostra/mojo_mostra.so"
            if version != "editable":
                # Bundle pure-Mojo Apache-2.0 GPU plugin sources (zero MAX
                # binaries) so prebuilt CPU wheels auto-enable GPU support when
                # `mostra[max]` / `max-core` is installed alongside them.
                gpu_plugin_files = (
                    "src/mostra/__init__.mojo",
                    "src/mostra/_internal/__init__.mojo",
                    "src/mostra/_internal/os_sync.mojo",
                    "src/mostra/interop/__init__.mojo",
                    "src/mostra/interop/_py_capi.mojo",
                    "src/mostra/interop/_py_abi.mojo",
                    "python/src/interop/python_gpu_backend.mojo",
                    "python/src/interop/python_gpu_plugin.mojo",
                )
                for rel_path in gpu_plugin_files:
                    src_file = project_root / rel_path
                    if src_file.is_file():
                        force_include[str(src_file)] = f"mostra/_gpu_src/{rel_path}"

    @override
    def finalize(
        self, version: str, build_data: dict[str, object], artifact_path: str
    ) -> None:
        if self._build_tmp_dir is not None:
            self._build_tmp_dir.cleanup()
            self._build_tmp_dir = None
