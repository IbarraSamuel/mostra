"""Hatchling custom build hook compiling mostra's Mojo CPython extension (`mojo_mostra.so`)."""

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import override

from hatchling.builders.config import BuilderConfig
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import sys_tags


def _detect_platform_tag() -> str:
    """Detect the target wheel platform tag from Modular wheel metadata or active host."""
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

    # Fallback for conda/pixi environments where mojo-compiler is installed as a conda package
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
    """Return True if MAX Mojo GPU libraries are installed in the build environment."""
    for dist_name in ("max-mojo-libs", "max-core", "max"):
        try:
            distribution(dist_name)
        except PackageNotFoundError:
            continue
        else:
            return True

    mojo_bin = shutil.which("mojo")
    if mojo_bin is not None:
        conda_max = Path(mojo_bin).resolve().parent.parent / "lib" / "mojo" / "max.mojoc"
        if conda_max.is_file():
            return True
    return False


class CustomBuildHook(BuildHookInterface[BuilderConfig]):
    @override
    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        if self.target_name == "sdist":
            return

        platform_tag = _detect_platform_tag()

        python_tag = next(
            (
                tag
                for tag in sys_tags()
                if tag.interpreter.startswith("cp") and tag.abi.startswith("cp")
            ),
            None,
        )
        if python_tag is None:
            msg = "Could not determine the active CPython wheel tag"
            raise RuntimeError(msg)

        build_data["tag"] = (
            f"{python_tag.interpreter}-{python_tag.abi}-{platform_tag}"
        )
        build_data["pure_python"] = False

        project_root = Path(self.root)
        source = project_root / "src" / "interop" / "python_interop.mojo"
        if not source.is_file():
            msg = f"Mojo source file not found: {source}"
            raise FileNotFoundError(msg)

        gpu_source = (
            project_root / "python" / "src" / "interop" / "python_gpu_interop.mojo"
        )
        use_gpu_entry = _has_max_gpu_support() and gpu_source.is_file()

        output = project_root / "python" / "src" / "mostra" / "mojo_mostra.so"
        output.parent.mkdir(parents=True, exist_ok=True)

        runtime_rpath = (
            "@loader_path/../modular/lib"
            if sys.platform == "darwin"
            else "$ORIGIN/../modular/lib"
        )

        cmd = ["mojo", "build"]
        if use_gpu_entry:
            cmd.extend(["-I", str(project_root), str(gpu_source)])
        else:
            cmd.append(str(source))
        cmd.extend(
            [
                "--emit",
                "shared-lib",
                "-o",
                str(output),
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                runtime_rpath,
            ]
        )

        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            cmd,
            cwd=project_root,
            check=True,
        )

        force_include = build_data.setdefault("force_include", {})
        if isinstance(force_include, dict):
            force_include[str(output)] = "mostra/mojo_mostra.so"
