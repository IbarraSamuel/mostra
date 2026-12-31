"""On-demand cached loader for Mostra's optional MAX GPU backend plugin.

When `mostra` is installed from a prebuilt CPU-only wheel alongside `mostra[max]`
(or any environment providing MAX Mojo libraries), this module compiles the
lightweight `_mostra_gpu_plugin` shared library once for the host accelerator,
caches it under `MOSTRA_CACHE_DIR` (or `~/.cache/mostra/gpu/`), and registers
its C-ABI callbacks into `mojo_mostra` via a `mostra.gpu_backend.v1` PyCapsule.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, cast

from mostra import mojo_mostra

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_GPU_PLUGIN_ABI_VERSION = "mostra.gpu_plugin.v1"
_PLUGIN_MOD_NAME = "_mostra_gpu_plugin"
_EDITABLE_PARENT_DEPTH = 3
_PLUGIN_REL_FILES: tuple[str, ...] = (
    "src/mostra/__init__.mojo",
    "src/mostra/_internal/__init__.mojo",
    "src/mostra/_internal/os_sync.mojo",
    "src/mostra/interop/__init__.mojo",
    "src/mostra/interop/_py_capi.mojo",
    "src/mostra/interop/_py_abi.mojo",
    "python/src/interop/python_gpu_backend.mojo",
    "python/src/interop/python_gpu_plugin.mojo",
)


class _PluginState:
    __slots__ = ("attempted", "lock", "module")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.attempted: bool = False
        self.module: ModuleType | None = None

    def is_settled(self) -> bool:
        return bool(mojo_mostra._is_gpu_backend_registered()) or self.attempted  # ruff: ignore[private-member-access]


_STATE = _PluginState()


def _gpu_cache_dir() -> Path:
    env_dir = os.environ.get("MOSTRA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "gpu"
    return Path.home() / ".cache" / "mostra" / "gpu"


def _resolve_target_flags() -> list[str]:
    env_cpu = os.environ.get("MOSTRA_TARGET_CPU", "").strip()
    env_features = os.environ.get("MOSTRA_TARGET_FEATURES", "").strip()

    if env_cpu.lower() == "native":
        return []
    flags: list[str] = []
    if env_cpu:
        flags.extend(["--target-cpu", env_cpu])
    if env_features:
        flags.extend(["--target-features", env_features])
    return flags


def _find_modular_pkg_dir() -> Path | None:
    spec = importlib.util.find_spec("modular")
    if spec is None or spec.submodule_search_locations is None:
        return None
    for loc in spec.submodule_search_locations:
        candidate = Path(loc)
        if candidate.is_dir():
            return candidate
    return None


def _find_mojo_binary() -> str | None:
    for py_dir in (Path(sys.executable).parent, Path(sys.executable).resolve().parent):
        candidate = py_dir / "mojo"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    mod_dir = _find_modular_pkg_dir()
    if mod_dir is not None:
        candidate = mod_dir / "bin" / "mojo"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("mojo")


def _build_subprocess_env(mojo_bin: str) -> dict[str, str]:
    env = os.environ.copy()
    conda_prefix = env.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        try:
            in_conda = (
                Path(mojo_bin).resolve().is_relative_to(Path(conda_prefix).resolve())
            )
        except OSError:
            in_conda = False
        if not in_conda:
            env.pop("CONDA_PREFIX", None)
    return env


def _resolve_runtime_lib_dir(mojo_bin: str) -> Path | None:
    mojo_resolved = Path(mojo_bin).resolve()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        try:
            conda_root = Path(conda_prefix).resolve()
            conda_lib = conda_root / "lib"
            if mojo_resolved.is_relative_to(conda_root) and conda_lib.is_dir():
                return conda_lib
        except OSError:
            pass

    mod_dir = _find_modular_pkg_dir()
    if mod_dir is not None and (mod_dir / "lib").is_dir():
        return mod_dir / "lib"

    env_root = mojo_resolved.parent.parent
    for pattern in (
        "lib/python*/site-packages/modular/lib",
        "lib64/python*/site-packages/modular/lib",
    ):
        for candidate in sorted(env_root.glob(pattern)):
            if candidate.is_dir():
                return candidate

    direct_lib = env_root / "lib"
    lib_markers = (
        "libAsyncRTMojoBindings.dylib",
        "libAsyncRTMojoBindings.so",
        "libKGENCompilerRTShared.dylib",
        "libKGENCompilerRTShared.so",
    )
    if direct_lib.is_dir() and any((direct_lib / m).exists() for m in lib_markers):
        return direct_lib
    return None


def _detect_max_mojo_libs(mojo_bin: str | None) -> tuple[bool, str]:
    for dist_name in ("max-mojo-libs", "max-core", "max"):
        try:
            dist = importlib.metadata.distribution(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        return True, f"{dist_name}=={dist.version}"

    candidates: list[Path] = []
    mod_dir = _find_modular_pkg_dir()
    if mod_dir is not None:
        candidates.append(mod_dir / "lib" / "mojo" / "max.mojoc")
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "lib" / "mojo" / "max.mojoc")
    if mojo_bin is not None:
        candidates.append(
            Path(mojo_bin).resolve().parent.parent / "lib" / "mojo" / "max.mojoc"
        )

    for path in candidates:
        if path.is_file():
            try:
                st = path.stat()
            except OSError:
                return True, f"mojoc:{path}"
            else:
                return True, f"mojoc:{st.st_size}:{st.st_mtime_ns}"
    return False, ""


def _find_gpu_src_dir() -> Path | None:
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_gpu_src"
    plugin_rel = Path("python/src/interop/python_gpu_plugin.mojo")
    if (bundled / plugin_rel).is_file():
        return bundled
    if len(pkg_dir.parents) >= _EDITABLE_PARENT_DEPTH:
        repo_root = pkg_dir.parents[_EDITABLE_PARENT_DEPTH - 1]
        if (repo_root / plugin_rel).is_file():
            return repo_root
    return None


def _query_mojo_version(mojo_bin: str) -> str:
    proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [mojo_bin, "--version"],
        env=_build_subprocess_env(mojo_bin),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip() or proc.stderr.strip() or "unknown"


def _compute_plugin_cache_key(
    *,
    gpu_src_dir: Path,
    mojo_version: str,
    max_fingerprint: str,
    runtime_lib_dir: str,
    target_flags: list[str],
) -> str:
    src_hasher = hashlib.sha256()
    for rel in _PLUGIN_REL_FILES:
        src_path = gpu_src_dir / rel
        if src_path.is_file():
            src_hasher.update(rel.encode("utf-8"))
            src_hasher.update(b"\0")
            src_hasher.update(src_path.read_bytes())
            src_hasher.update(b"\0")

    payload = json.dumps(
        {
            "abi": _GPU_PLUGIN_ABI_VERSION,
            "platform": sys.platform,
            "arch": platform.machine(),
            "mojo_version": mojo_version,
            "max_fingerprint": max_fingerprint,
            "runtime_lib_dir": runtime_lib_dir,
            "target_flags": target_flags,
            "sources_sha256": src_hasher.hexdigest(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _compile_gpu_plugin(
    *,
    mojo_bin: str,
    gpu_src_dir: Path,
    runtime_lib_dir: Path | None,
    target_flags: list[str],
    so_path: Path,
) -> None:
    so_path.parent.mkdir(parents=True, exist_ok=True)
    plugin_src = gpu_src_dir / "python" / "src" / "interop" / "python_gpu_plugin.mojo"
    with tempfile.TemporaryDirectory(
        dir=so_path.parent, prefix=".build_gpu_plugin_"
    ) as tmp_dir_str:
        tmp_so = Path(tmp_dir_str) / f"{_PLUGIN_MOD_NAME}.so"
        cmd = [
            mojo_bin,
            "build",
            "--optimization-level",
            "3",
            *target_flags,
            "-I",
            str(gpu_src_dir / "src"),
            "-I",
            str(gpu_src_dir / "python" / "src" / "interop"),
            str(plugin_src),
            "--emit",
            "shared-lib",
            "-o",
            str(tmp_so),
        ]
        if runtime_lib_dir is not None:
            cmd.extend(["-Xlinker", "-rpath", "-Xlinker", str(runtime_lib_dir)])
        proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            cmd,
            env=_build_subprocess_env(mojo_bin),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            details = proc.stderr.strip() or proc.stdout.strip()
            msg = (
                "Failed to compile Mostra MAX GPU plugin "
                f"(exit code {proc.returncode}):\n{details}"
            )
            raise RuntimeError(msg)
        tmp_so.replace(so_path)


def _load_and_register_plugin(so_path: Path) -> bool:
    spec = importlib.util.spec_from_file_location(_PLUGIN_MOD_NAME, so_path)
    if spec is None or spec.loader is None:
        msg = f"Failed to load Mostra MAX GPU plugin at {so_path}"
        raise RuntimeError(msg)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _STATE.module = mod
    get_capsule = cast("Callable[[], object]", mod.get_gpu_backend_capsule)
    return bool(mojo_mostra._register_gpu_backend_capsule(get_capsule()))  # ruff: ignore[private-member-access]


def _prepare_and_load_plugin(
    *,
    mojo_bin: str,
    gpu_src_dir: Path,
    max_fingerprint: str,
) -> bool:
    mojo_version = _query_mojo_version(mojo_bin)
    runtime_lib_dir = _resolve_runtime_lib_dir(mojo_bin)
    target_flags = _resolve_target_flags()
    digest = _compute_plugin_cache_key(
        gpu_src_dir=gpu_src_dir,
        mojo_version=mojo_version,
        max_fingerprint=max_fingerprint,
        runtime_lib_dir=str(runtime_lib_dir) if runtime_lib_dir is not None else "",
        target_flags=target_flags,
    )
    so_path = _gpu_cache_dir() / f"{_PLUGIN_MOD_NAME}_{digest}.so"
    if not so_path.is_file():
        _compile_gpu_plugin(
            mojo_bin=mojo_bin,
            gpu_src_dir=gpu_src_dir,
            runtime_lib_dir=runtime_lib_dir,
            target_flags=target_flags,
            so_path=so_path,
        )
    return _load_and_register_plugin(so_path)


def ensure_gpu_backend() -> bool:
    """Ensure Mostra's MAX GPU backend is registered if MAX libraries are installed.

    Returns
    -------
    bool
        `True` if a supported GPU accelerator is active after registration,
        otherwise `False`.
    """
    if _STATE.is_settled():
        return bool(mojo_mostra.has_gpu())

    with _STATE.lock:
        if _STATE.is_settled():
            return bool(mojo_mostra.has_gpu())
        _STATE.attempted = True

        disabled = os.environ.get("MOSTRA_DISABLE_GPU_PLUGIN", "").strip().lower()
        if disabled in {"1", "true", "yes"}:
            return False

        mojo_bin = _find_mojo_binary()
        has_max, max_fingerprint = _detect_max_mojo_libs(mojo_bin)
        gpu_src_dir = _find_gpu_src_dir() if has_max and mojo_bin is not None else None
        if not has_max or mojo_bin is None or gpu_src_dir is None:
            return False

        try:
            return _prepare_and_load_plugin(
                mojo_bin=mojo_bin,
                gpu_src_dir=gpu_src_dir,
                max_fingerprint=max_fingerprint,
            )
        except Exception as exc:  # ruff: ignore[blind-except]
            warnings.warn(
                f"Mostra detected MAX GPU libraries but could not initialize the "
                f"GPU plugin (falling back to CPU): {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
