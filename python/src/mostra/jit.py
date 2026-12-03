"""On-demand Mojo JIT compilation and `@mojo_task` decorator for Python Mostra."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import sysconfig
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from mostra.native import NativeTask, native_stage

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

type MojoStageKind = Literal["int64", "float64", "arrow_float64", "arrow_int64"]

_WRAPPER_ABI_VERSION = "mostra.jit.v2"

_KIND_TO_ABI: dict[MojoStageKind, int] = {
    "int64": 0,
    "float64": 1,
    "arrow_float64": 3,
    "arrow_int64": 4,
}

_DEF_PREFIX_RE = re.compile(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RAISES_RE = re.compile(r"\braises\b")
_MOJO_FENCE_RE = re.compile(r"```mojo\s*\n(.*?)```", re.DOTALL)

_MOJO_VERSION_CACHE: dict[tuple[str, int], str] = {}
_LOADED_MODULE_CACHE: dict[Path, ModuleType] = {}


@dataclass(frozen=True, slots=True)
class _ParsedMojoFn:
    """Parsed top-level Mojo `def` signature."""

    name: str
    params: list[tuple[str, str]]
    return_type: str
    is_raising: bool


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("MOSTRA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "mostra" / "jit"


def _resolve_target_flags() -> list[str]:
    env_cpu = os.environ.get("MOSTRA_TARGET_CPU", "").strip()
    env_features = os.environ.get("MOSTRA_TARGET_FEATURES", "").strip()

    if env_cpu.lower() == "native":
        return []
    if env_cpu:
        flags = ["--target-cpu", env_cpu]
        if env_features:
            flags.extend(["--target-features", env_features])
        return flags
    if env_features:
        return ["--target-features", env_features]
    return []


def _find_mojo_binary() -> str:
    mojo_bin = shutil.which("mojo")
    if mojo_bin is None:
        msg = (
            "Could not locate the 'mojo' compiler binary on PATH. "
            "Install Mojo or ensure 'mojo' is available on PATH to use "
            "compile_mojo_stage() and @mojo_task."
        )
        raise RuntimeError(msg)
    return mojo_bin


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


def _find_modular_pkg_lib_dir() -> Path | None:
    spec = importlib.util.find_spec("modular")
    if spec is None or spec.submodule_search_locations is None:
        return None
    for loc in spec.submodule_search_locations:
        candidate = Path(loc) / "lib"
        if candidate.is_dir():
            return candidate
    return None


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

    pkg_lib = _find_modular_pkg_lib_dir()
    if pkg_lib is not None:
        return pkg_lib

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


def _query_mojo_version(mojo_bin: str) -> str:
    try:
        mtime_ns = Path(mojo_bin).stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    cache_key = (mojo_bin, mtime_ns)
    cached = _MOJO_VERSION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [mojo_bin, "--version"],
            env=_build_subprocess_env(mojo_bin),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        msg = f"Failed to query Mojo version from {mojo_bin!r}: {exc}"
        raise RuntimeError(msg) from exc

    version_str = proc.stdout.strip() or proc.stderr.strip() or "unknown"
    _MOJO_VERSION_CACHE[cache_key] = version_str
    return version_str


def _normalize_inline_source(raw: str) -> str:
    stripped = raw.lstrip("\r\n")
    return textwrap.dedent(stripped).rstrip()


def _load_source_text(source: str | Path) -> tuple[str, str | None]:
    if isinstance(source, Path):
        if not source.is_file():
            msg = f"Mojo source file not found: {source}"
            raise FileNotFoundError(msg)
        return source.read_text(encoding="utf-8"), source.stem

    if "\n" not in source and "\r" not in source:
        candidate = source.strip()
        if candidate.endswith(".mojo"):
            path = Path(candidate)
            if not path.is_file():
                msg = f"Mojo source file not found: {path}"
                raise FileNotFoundError(msg)
            return path.read_text(encoding="utf-8"), path.stem
        path = Path(candidate)
        if candidate and path.is_file():
            return path.read_text(encoding="utf-8"), path.stem

    return _normalize_inline_source(source), None


def _skip_balanced(
    text: str, start: int, open_ch: str, close_ch: str
) -> tuple[int, str]:
    depth = 0
    idx = start
    n = len(text)
    in_quote: str | None = None
    while idx < n:
        ch = text[idx]
        if in_quote is not None:
            if ch == "\\" and idx + 1 < n:
                idx += 2
                continue
            if ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch in {'"', "'"}:
            in_quote = ch
            idx += 1
            continue
        if ch == "#":
            nl = text.find("\n", idx)
            idx = n if nl == -1 else nl + 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx + 1, text[start + 1 : idx]
        idx += 1
    msg = f"Unterminated {open_ch}{close_ch} in Mojo function signature"
    raise ValueError(msg)


def _consume_quoted(text: str, idx: int) -> int:
    quote = text[idx]
    idx += 1
    n = len(text)
    while idx < n:
        if text[idx] == "\\" and idx + 1 < n:
            idx += 2
            continue
        if text[idx] == quote:
            return idx + 1
        idx += 1
    return n


def _split_raw_params(raw_params: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    idx = 0
    n = len(raw_params)
    while idx < n:
        ch = raw_params[idx]
        if ch in {'"', "'"}:
            end_idx = _consume_quoted(raw_params, idx)
            cur.append(raw_params[idx:end_idx])
            idx = end_idx
            continue
        if ch in {"(", "[", "{"}:
            depth += 1
        elif ch in {")", "]", "}"}:
            depth -= 1
        elif ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                items.append(part)
            cur = []
            idx += 1
            continue
        cur.append(ch)
        idx += 1
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _parse_param_decl(item: str) -> tuple[str, str]:
    no_default = item.split("=", maxsplit=1)[0].strip()
    if ":" in no_default:
        name_part, type_part = no_default.split(":", maxsplit=1)
        return name_part.strip().split()[-1], type_part.strip()
    return no_default.split()[-1], ""


def _split_top_level_params(raw_params: str) -> list[tuple[str, str]]:
    return [
        _parse_param_decl(item)
        for item in _split_raw_params(raw_params)
        if item not in {"/", "*"}
    ]


def _parse_def_header(source_text: str, idx: int) -> tuple[_ParsedMojoFn | None, int]:
    match = _DEF_PREFIX_RE.match(source_text, idx)
    if match is None:
        return None, idx

    n = len(source_text)
    fn_name = match.group(1)
    cursor = match.end()
    while cursor < n and source_text[cursor].isspace():
        cursor += 1
    if cursor < n and source_text[cursor] == "[":
        cursor, _ = _skip_balanced(source_text, cursor, "[", "]")
        while cursor < n and source_text[cursor].isspace():
            cursor += 1
    if cursor >= n or source_text[cursor] != "(":
        return None, idx

    cursor, raw_params = _skip_balanced(source_text, cursor, "(", ")")
    colon_pos = source_text.find(":", cursor)
    header_tail = source_text[cursor:colon_pos].strip() if colon_pos != -1 else ""
    is_raising = bool(_RAISES_RE.search(header_tail))
    ret_type = (
        header_tail.split("->", maxsplit=1)[1].strip() if "->" in header_tail else ""
    )
    parsed = _ParsedMojoFn(
        name=fn_name,
        params=_split_top_level_params(raw_params),
        return_type=ret_type,
        is_raising=is_raising,
    )
    next_idx = colon_pos + 1 if colon_pos != -1 else cursor
    return parsed, next_idx


def _scan_mojo_top_level_defs(source_text: str) -> list[_ParsedMojoFn]:
    defs: list[_ParsedMojoFn] = []
    idx = 0
    n = len(source_text)
    at_line_start = True

    while idx < n:
        if source_text.startswith('"""', idx) or source_text.startswith("'''", idx):
            delim = source_text[idx : idx + 3]
            end = source_text.find(delim, idx + 3)
            if end == -1:
                break
            idx = end + 3
            at_line_start = False
            continue

        ch = source_text[idx]
        if ch == "#":
            nl = source_text.find("\n", idx)
            if nl == -1:
                break
            idx = nl + 1
            at_line_start = True
            continue
        if ch == "\n":
            idx += 1
            at_line_start = True
            continue

        if at_line_start:
            parsed, next_idx = _parse_def_header(source_text, idx)
            if parsed is not None:
                defs.append(parsed)
                idx = next_idx
                at_line_start = False
                continue

        at_line_start = False
        idx += 1

    return defs


def _select_target_fn(
    defs: list[_ParsedMojoFn],
    fn_name: str | None,
    preferred_name: str | None = None,
) -> _ParsedMojoFn:
    by_name = {d.name: d for d in defs}
    if fn_name is not None:
        selected = by_name.get(fn_name)
        if selected is None:
            available = ", ".join(d.name for d in defs) or "<none>"
            msg = f"Mojo function {fn_name!r} not found in source (found: {available})"
            raise ValueError(msg)
        return selected

    if preferred_name is not None and preferred_name in by_name:
        return by_name[preferred_name]

    public_defs = [d for d in defs if not d.name.startswith("_")]
    candidates = public_defs or defs
    if not candidates:
        msg = "No top-level Mojo `def` function found in source"
        raise ValueError(msg)
    if len(candidates) > 1:
        names = ", ".join(d.name for d in candidates)
        msg = (
            f"Multiple top-level Mojo functions found ({names}); "
            "specify fn_name=... explicitly"
        )
        raise ValueError(msg)
    return candidates[0]


def _build_scalar_entry(
    target: _ParsedMojoFn,
    kind: Literal["int64", "float64"],
) -> str:
    if len(target.params) != 1:
        msg = (
            f"Mojo function {target.name!r} for kind={kind!r} must accept "
            f"exactly 1 argument, got {len(target.params)}"
        )
        raise ValueError(msg)

    param_type = target.params[0][1]
    ret_type = target.return_type
    if kind == "int64":
        arg_expr = "Int(x)" if param_type == "Int" else "x"
        call_expr = f"{target.name}({arg_expr})"
        if ret_type == "Int":
            call_expr = f"Int64({call_expr})"
        body = (
            f"    try:\n        return {call_expr}\n"
            "    except:\n        return Int64(0)"
            if target.is_raising
            else f"    return {call_expr}"
        )
        return (
            "def __mj_entry(\n"
            "    x: Int64,\n"
            "    ctx: Optional[__mj_OpaquePointer[MutUntrackedOrigin]],\n"
            ') abi("C") -> Int64:\n'
            "    _ = ctx\n"
            f"{body}\n"
        )

    call_expr = f"{target.name}(x)"
    body = (
        f"    try:\n        return {call_expr}\n    except:\n        return 0.0"
        if target.is_raising
        else f"    return {call_expr}"
    )
    return (
        "def __mj_entry(\n"
        "    x: Float64,\n"
        "    ctx: Optional[__mj_OpaquePointer[MutUntrackedOrigin]],\n"
        ') abi("C") -> Float64:\n'
        "    _ = ctx\n"
        f"{body}\n"
    )


def _format_arrow_call_return(
    call_expr: str, ret_type: str, *, is_raising: bool
) -> str:
    if ret_type in {"", "None", "NoneType"}:
        if is_raising:
            return (
                "    try:\n"
                f"        {call_expr}\n"
                "        return Int32(0)\n"
                "    except:\n"
                "        return Int32(-5)"
            )
        return f"    {call_expr}\n    return Int32(0)"

    ret_expr = f"Int32({call_expr})" if ret_type == "Int" else call_expr
    if is_raising:
        return (
            "    try:\n"
            f"        return {ret_expr}\n"
            "    except:\n"
            "        return Int32(-5)"
        )
    return f"    return {ret_expr}"


def _build_arrow_entry(
    target: _ParsedMojoFn,
    kind: Literal["arrow_float64", "arrow_int64"],
) -> str:
    elem_type = "Float64" if kind == "arrow_float64" else "Int64"
    arity = len(target.params)
    expected_single_arg_count = 1
    expected_span_arg_count = 2
    expected_ptr_arg_count = 3
    expected_abi_arg_count = 4

    if arity == expected_single_arg_count:
        elem_call = f"{target.name}(in_ptr[unsafe_offset=i])"
        if elem_type == "Int64" and target.return_type == "Int":
            elem_call = f"Int64({elem_call})"
        loop_body = (
            "        try:\n"
            f"            out_ptr[unsafe_offset=i] = {elem_call}\n"
            "        except:\n"
            "            return Int32(-5)\n"
            if target.is_raising
            else f"        out_ptr[unsafe_offset=i] = {elem_call}\n"
        )
        inner = (
            "    _ = ctx\n"
            "    var n = Int(length)\n"
            "    for i in range(n):\n"
            f"{loop_body}"
            "    return Int32(0)\n"
        )
    elif arity == expected_span_arg_count:
        call_block = _format_arrow_call_return(
            f"{target.name}(inp, outp)",
            target.return_type,
            is_raising=target.is_raising,
        )
        inner = (
            "    _ = ctx\n"
            "    if length <= 0:\n"
            "        return Int32(0)\n"
            f"    var inp = __mj_Span[{elem_type}, ImmUntrackedOrigin](\n"
            "        unsafe_ptr=in_ptr, length=Int(length)\n"
            "    )\n"
            f"    var outp = __mj_MutSpan[{elem_type}, MutUntrackedOrigin](\n"
            "        unsafe_ptr=out_ptr, length=Int(length)\n"
            "    )\n"
            f"{call_block}\n"
        )
    elif arity == expected_ptr_arg_count:
        len_type = target.params[2][1]
        len_arg = "Int(length)" if len_type == "Int" else "length"
        call_block = _format_arrow_call_return(
            f"{target.name}(in_ptr, out_ptr, {len_arg})",
            target.return_type,
            is_raising=target.is_raising,
        )
        inner = (
            f"    _ = ctx\n    if length <= 0:\n        return Int32(0)\n{call_block}\n"
        )
    elif arity == expected_abi_arg_count:
        len_type = target.params[2][1]
        len_arg = "Int(length)" if len_type == "Int" else "length"
        call_block = _format_arrow_call_return(
            f"{target.name}(in_ptr, out_ptr, {len_arg}, ctx)",
            target.return_type,
            is_raising=target.is_raising,
        )
        inner = (
            "    if length <= 0:\n"
            "        _ = ctx\n"
            "        return Int32(0)\n"
            f"{call_block}\n"
        )
    else:
        msg = (
            f"Mojo function {target.name!r} for kind={kind!r} must accept "
            "1 (elementwise), 2 (Span/MutSpan), 3 (in_ptr, out_ptr, length), or "
            f"4 (in_ptr, out_ptr, length, ctx) arguments, got {arity}"
        )
        raise ValueError(msg)

    return (
        "def __mj_entry(\n"
        f"    in_ptr: Pointer[{elem_type}, ImmUntrackedOrigin],\n"
        f"    out_ptr: Pointer[{elem_type}, MutUntrackedOrigin],\n"
        "    length: Int64,\n"
        "    ctx: Optional[__mj_OpaquePointer[MutUntrackedOrigin]],\n"
        ') abi("C") -> Int32:\n'
        f"{inner}"
    )


def _generate_wrapper_source(
    user_source: str,
    target: _ParsedMojoFn,
    kind: MojoStageKind,
    mod_name: str,
) -> str:
    kind_code = _KIND_TO_ABI[kind]
    if kind == "int64":
        entry_block = _build_scalar_entry(target, "int64")
        fn_type = (
            "def(Int64, Optional[__mj_OpaquePointer[MutUntrackedOrigin]]) "
            'thin abi("C") -> Int64'
        )
    elif kind == "float64":
        entry_block = _build_scalar_entry(target, "float64")
        fn_type = (
            "def(Float64, Optional[__mj_OpaquePointer[MutUntrackedOrigin]]) "
            'thin abi("C") -> Float64'
        )
    elif kind == "arrow_float64":
        entry_block = _build_arrow_entry(target, "arrow_float64")
        fn_type = (
            "def(Pointer[Float64, ImmUntrackedOrigin], "
            "Pointer[Float64, MutUntrackedOrigin], Int64, "
            'Optional[__mj_OpaquePointer[MutUntrackedOrigin]]) thin abi("C") -> Int32'
        )
    else:
        entry_block = _build_arrow_entry(target, "arrow_int64")
        fn_type = (
            "def(Pointer[Int64, ImmUntrackedOrigin], "
            "Pointer[Int64, MutUntrackedOrigin], Int64, "
            'Optional[__mj_OpaquePointer[MutUntrackedOrigin]]) thin abi("C") -> Int32'
        )

    wrapper_tail = f"""
from std.collections import MutSpan as __mj_MutSpan, Span as __mj_Span
from std.ffi import (
    CStringSpan as __mj_CStringSpan,
    c_int as __mj_c_int,
)
from std.memory import (
    Layout as __mj_Layout,
    OpaquePointer as __mj_OpaquePointer,
    ThinAllocation as __mj_ThinAllocation,
    alloc as __mj_alloc,
    dealloc as __mj_dealloc,
)
from std.os import abort as __mj_abort
from std.python import Python as __mj_Python, PythonObject as __mj_PythonObject
from std.python._cpython import (
    Py_ssize_t as __mj_Py_ssize_t,
    PyCFunction as __mj_PyCFunction,
    PyMethodDef as __mj_PyMethodDef,
    PyObjectPtr as __mj_PyObjectPtr,
    PyTypeObjectPtr as __mj_PyTypeObjectPtr,
)

comptime __MJ_CAPSULE_NAME = StaticString("mostra.native_stage.v1")
comptime __MJ_KIND_CODE: Int32 = {kind_code}
comptime __MJ_MOD_GIL_NOT_USED = __mj_OpaquePointer[MutUntrackedOrigin](
    unsafe_from_address=1
)

comptime __MjNativeCtxDeleter = def(
    __mj_OpaquePointer[MutUntrackedOrigin]
) thin abi("C") -> None


@fieldwise_init
struct __MjNativeStageDescriptor(Copyable, Defaultable, Movable):
    var kind: Int32
    var _pad: Int32
    var fn_ptr: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var ctx: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var ctx_deleter: Optional[__MjNativeCtxDeleter]

    def __init__(out self):
        self.kind = 0
        self._pad = 0
        self.fn_ptr = None
        self.ctx = None
        self.ctx_deleter = None


def __mj_destroy_capsule(capsule: __mj_PyObjectPtr) abi("C"):
    ref cpython = __mj_Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            capsule, String(__MJ_CAPSULE_NAME)
        )
        var desc_ptr = raw_ptr.unsafe_bitcast[__MjNativeStageDescriptor]()
        __mj_dealloc(
            __mj_ThinAllocation(
                unsafe_owned_ptr=desc_ptr
            ).unsafe_with_layout(__mj_Layout[__MjNativeStageDescriptor].single())
        )
    except:
        pass
    if Bool(saved_exc):
        if cpython.lib.check_symbol("PyErr_SetRaisedException"):
            var set_fn = cpython.lib.borrow().get_function[
                def(__mj_PyObjectPtr) thin abi("C") -> None
            ]("PyErr_SetRaisedException")
            set_fn(saved_exc)
        else:
            var exc_type = cpython.PyObject_Type(saved_exc)
            var restore_fn = cpython.lib.borrow().get_function[
                def(
                    __mj_PyObjectPtr, __mj_PyObjectPtr, __mj_PyObjectPtr
                ) thin abi("C") -> None
            ]("PyErr_Restore")
            restore_fn(exc_type, saved_exc, __mj_PyObjectPtr())


{entry_block}

def __mj_get_capsule() raises -> __mj_PythonObject:
    var desc_alloc = __mj_alloc(__mj_Layout[__MjNativeStageDescriptor].single())
    var desc_ptr = desc_alloc^.unsafe_leak()
    var fn_val: {fn_type} = __mj_entry
    var fn_opaque = Pointer(to=fn_val).unsafe_bitcast[
        __mj_OpaquePointer[MutUntrackedOrigin]
    ]()[]
    desc_ptr.write(
        __MjNativeStageDescriptor(
            __MJ_KIND_CODE,
            0,
            fn_opaque,
            None,
            None,
        )
    )
    ref cpython = __mj_Python().cpython()
    var cap_ptr = cpython.PyCapsule_New(
        desc_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        __MJ_CAPSULE_NAME,
        __mj_destroy_capsule,
    )
    if not cap_ptr:
        __mj_dealloc(
            __mj_ThinAllocation(
                unsafe_owned_ptr=desc_ptr
            ).unsafe_with_layout(__mj_Layout[__MjNativeStageDescriptor].single())
        )
        raise Error("Failed to allocate mostra.native_stage.v1 PyCapsule")
    return __mj_PythonObject(from_owned=cap_ptr)


struct __MjPyObjectFT(Defaultable, Movable):
    var ob_tid: UInt64
    var ob_flags: UInt16
    var ob_mutex: UInt8
    var ob_gc_bits: UInt8
    var ob_ref_local: UInt32
    var ob_ref_shared: Int64
    var ob_type: __mj_PyTypeObjectPtr

    def __init__(out self):
        self.ob_tid = 0
        self.ob_flags = 4
        self.ob_mutex = 0
        self.ob_gc_bits = 0
        self.ob_ref_local = 0xFFFFFFFF
        self.ob_ref_shared = 0
        self.ob_type = {{}}


struct __MjPyModuleDefFT(Movable):
    var object_base: __MjPyObjectFT
    var m_init: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var m_index: __mj_Py_ssize_t
    var m_copy: __mj_PyObjectPtr
    var m_name: Optional[__mj_CStringSpan[ImmStaticOrigin]]
    var m_doc: Optional[__mj_CStringSpan[ImmStaticOrigin]]
    var m_size: __mj_Py_ssize_t
    var m_methods: Optional[Pointer[__mj_PyMethodDef, MutUntrackedOrigin]]
    var m_slots: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var m_traverse: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var m_clear: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]
    var m_free: Optional[__mj_OpaquePointer[MutUntrackedOrigin]]

    def __init__(out self, name: StaticString):
        self.object_base = __MjPyObjectFT()
        self.m_init = None
        self.m_index = 0
        self.m_copy = __mj_PyObjectPtr()
        self.m_name = name.as_c_string_span()
        self.m_doc = None
        self.m_size = -1
        self.m_methods = None
        self.m_slots = None
        self.m_traverse = None
        self.m_clear = None
        self.m_free = None


def __mj_get_capsule_cfunc(
    _self: __mj_PyObjectPtr, _ignored: __mj_PyObjectPtr
) abi("C") -> __mj_PyObjectPtr:
    try:
        var res = __mj_get_capsule()
        return res^.steal_data()
    except e:
        ref cpython = __mj_Python().cpython()
        var err_type = cpython.get_error_global("PyExc_Exception")
        var msg = String(e)
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return __mj_PyObjectPtr()


@export
def PyInit_{mod_name}() abi("C") -> __mj_PythonObject:
    try:
        ref cpython = __mj_Python().cpython()
        var mod_ptr: __mj_PyObjectPtr
        if cpython.lib.check_symbol("_Py_MergeZeroLocalRefcount"):
            var def_ptr = __mj_alloc(
                __mj_Layout[__MjPyModuleDefFT].single()
            ).unsafe_leak()
            def_ptr.unsafe_write(__MjPyModuleDefFT("{mod_name}"))
            var create_fn = cpython.lib.borrow().get_function[
                def(
                    __mj_OpaquePointer[MutUntrackedOrigin], __mj_c_int
                ) thin abi("C") -> __mj_PyObjectPtr
            ]("PyModule_Create2")
            mod_ptr = create_fn(
                def_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                __mj_c_int(1013),
            )
        else:
            mod_ptr = cpython.PyModule_Create("{mod_name}")
        if not Bool(mod_ptr):
            raise cpython.get_error()
        var mod = __mj_PythonObject(from_owned=mod_ptr)
        var methods_ptr = __mj_alloc(
            __mj_Layout[__mj_PyMethodDef](length=2)
        ).unsafe_leak()
        var cf: __mj_PyCFunction = __mj_get_capsule_cfunc
        var raw_cf = Pointer(to=cf).unsafe_bitcast[
            __mj_OpaquePointer[MutUntrackedOrigin]
        ]()[]
        var m0 = __mj_PyMethodDef()
        m0.method_name = StaticString("get_capsule").as_c_string_span()
        m0.method_impl = raw_cf
        m0.method_flags = __mj_c_int(0x0004)
        m0.method_docstring = StaticString(
            "Return a mostra.native_stage.v1 PyCapsule."
        ).as_c_string_span()
        methods_ptr.unsafe_offset(0).unsafe_write(m0)
        methods_ptr.unsafe_offset(1).unsafe_write(__mj_PyMethodDef())
        if (
            cpython.PyModule_AddFunctions(
                mod._obj_ptr,
                methods_ptr.unsafe_origin_cast[MutUntrackedOrigin](),
            )
            != 0
        ):
            raise cpython.get_error()
        if (
            cpython.lib.check_symbol("PyUnstable_Module_SetGIL")
            and Bool(mod._obj_ptr)
        ):
            var set_gil = cpython.lib.borrow().get_function[
                def(
                    __mj_PyObjectPtr, __mj_OpaquePointer[MutUntrackedOrigin]
                ) thin abi("C") -> __mj_c_int
            ]("PyUnstable_Module_SetGIL")
            var rc = set_gil(mod._obj_ptr, __MJ_MOD_GIL_NOT_USED)
            if rc < 0:
                cpython.PyErr_Clear()
        return mod
    except e:
        __mj_abort(String("failed to create Mojo JIT module: ", e))
"""
    return f"{user_source.rstrip()}\n{wrapper_tail}"


def _compute_cache_key(
    *,
    kind: MojoStageKind,
    fn_name: str,
    source_text: str,
    build_env: tuple[str, str, list[str]],
) -> str:
    mojo_version, runtime_lib_dir, target_flags = build_env
    gil_disabled = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    payload = json.dumps(
        {
            "abi": _WRAPPER_ABI_VERSION,
            "platform": sys.platform,
            "arch": platform.machine(),
            "py": f"{sys.version_info.major}.{sys.version_info.minor}",
            "gil_disabled": gil_disabled,
            "mojo_version": mojo_version,
            "runtime_lib_dir": runtime_lib_dir,
            "kind": kind,
            "fn_name": fn_name,
            "source": source_text,
            "target_flags": target_flags,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _load_compiled_module(mod_name: str, so_path: Path) -> ModuleType:
    resolved = so_path.resolve()
    cached = _LOADED_MODULE_CACHE.get(resolved)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        msg = f"Failed to load compiled Mojo extension module at {so_path}"
        raise RuntimeError(msg)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _LOADED_MODULE_CACHE[resolved] = mod
    return mod


def _build_and_cache_so(
    *,
    mojo_bin: str,
    target_flags: list[str],
    wrapped_source: str,
    fn_name: str,
    so_path: Path,
) -> None:
    mod_name = so_path.stem
    runtime_lib_dir = _resolve_runtime_lib_dir(mojo_bin)
    so_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=so_path.parent, prefix=f".build_{mod_name}_"
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        src_path = tmp_dir / f"{mod_name}.mojo"
        tmp_so_path = tmp_dir / f"{mod_name}.so"
        src_path.write_text(wrapped_source, encoding="utf-8")
        cmd = [
            mojo_bin,
            "build",
            "--optimization-level",
            "3",
            *target_flags,
            str(src_path),
            "--emit",
            "shared-lib",
            "-o",
            str(tmp_so_path),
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
                f"Mojo JIT compilation failed for {fn_name!r} "
                f"(exit code {proc.returncode}):\n{details}"
            )
            raise RuntimeError(msg)
        tmp_so_path.replace(so_path)


def _compile_source_internal(
    source: str | Path,
    *,
    kind: MojoStageKind,
    fn_name: str | None,
    name: str | None,
    preferred_fn_name: str | None = None,
) -> NativeTask[Any, Any]:
    if kind not in _KIND_TO_ABI:
        msg = (
            f"Unsupported Mojo stage kind {kind!r}; expected one of "
            "'int64', 'float64', 'arrow_float64', 'arrow_int64'"
        )
        raise ValueError(msg)

    mojo_bin = _find_mojo_binary()
    mojo_version = _query_mojo_version(mojo_bin)
    source_text, _ = _load_source_text(source)
    target = _select_target_fn(
        _scan_mojo_top_level_defs(source_text),
        fn_name,
        preferred_name=preferred_fn_name,
    )
    stage_name = name if name is not None else (preferred_fn_name or target.name)

    target_flags = _resolve_target_flags()
    runtime_dir = _resolve_runtime_lib_dir(mojo_bin)
    digest = _compute_cache_key(
        kind=kind,
        fn_name=target.name,
        source_text=source_text,
        build_env=(
            mojo_version,
            str(runtime_dir) if runtime_dir is not None else "",
            target_flags,
        ),
    )
    mod_name = f"_mostra_jit_{digest}"
    so_path = _default_cache_dir() / f"{mod_name}.so"

    if not so_path.is_file():
        _build_and_cache_so(
            mojo_bin=mojo_bin,
            target_flags=target_flags,
            wrapped_source=_generate_wrapper_source(
                source_text, target, kind, mod_name
            ),
            fn_name=target.name,
            so_path=so_path,
        )

    mod = _load_compiled_module(mod_name, so_path)
    get_capsule = cast("Callable[[], object]", mod.get_capsule)
    return native_stage(get_capsule(), name=stage_name)


def compile_mojo_stage(
    source: str | Path,
    *,
    kind: MojoStageKind = "int64",
    fn_name: str | None = None,
    name: str | None = None,
) -> NativeTask[Any, Any]:
    """Compile Mojo source code or a `.mojo` file into a GIL-free `NativeTask`.

    Generates a lightweight `mostra.native_stage.v1` PyCapsule extension
    module, compiles it with `mojo build --optimization-level 3 --emit
    shared-lib`, caches the resulting `.so` under `MOSTRA_CACHE_DIR`
    (defaulting to `~/.cache/mostra/jit/`), and wraps the loaded capsule in a
    composable `NativeTask`.

    Parameters
    ----------
    source : str | Path
        Inline Mojo source string or path to a `.mojo` source file.
    kind : {"int64", "float64", "arrow_float64", "arrow_int64"}, optional
        Native stage ABI signature kind (`"int64"` by default).
    fn_name : str | None, optional
        Top-level Mojo `def` name to export. Automatically inferred when the
        source defines a single public `def`.
    name : str | None, optional
        Display name for the resulting `NativeTask`. Defaults to `fn_name`.

    Returns
    -------
    NativeTask[Any, Any]
        Composable GIL-free native stage ready for `|`, `&`, `map_stage`, and
        `stream_stage`.
    """
    return _compile_source_internal(source, kind=kind, fn_name=fn_name, name=name)


@overload
def mojo_task(
    source: Callable[..., Any],
) -> NativeTask[Any, Any]: ...


@overload
def mojo_task(
    source: str | Path,
    *,
    kind: MojoStageKind = "int64",
    fn_name: str | None = None,
    name: str | None = None,
) -> NativeTask[Any, Any]: ...


@overload
def mojo_task(
    source: None = None,
    *,
    kind: MojoStageKind = "int64",
    fn_name: str | None = None,
    name: str | None = None,
) -> Callable[[Callable[..., Any]], NativeTask[Any, Any]]: ...


def mojo_task(
    source: str | Path | Callable[..., Any] | None = None,
    *,
    kind: MojoStageKind = "int64",
    fn_name: str | None = None,
    name: str | None = None,
) -> NativeTask[Any, Any] | Callable[[Callable[..., Any]], NativeTask[Any, Any]]:
    """Compile a Mojo stage from a decorated function docstring, string, or file.

    Supports three invocation styles:

    1. Bare decorator (`@mojo_task`) on a Python function whose docstring
       contains Mojo code.
    2. Parameterized decorator (`@mojo_task(kind="float64", name="...")`) on a
       Python function whose docstring contains Mojo code.
    3. Direct call (`mojo_task(source_or_path, kind=..., fn_name=..., name=...)`)
       returning a `NativeTask`.

    Parameters
    ----------
    source : str | Path | Callable[..., Any] | None, optional
        Decorated Python function, inline Mojo source string, or `.mojo` path.
    kind : {"int64", "float64", "arrow_float64", "arrow_int64"}, optional
        Native stage ABI signature kind (`"int64"` by default).
    fn_name : str | None, optional
        Top-level Mojo `def` name to export.
    name : str | None, optional
        Display name for the resulting `NativeTask`.

    Returns
    -------
    NativeTask[Any, Any] | Callable[[Callable[..., Any]], NativeTask[Any, Any]]
        Compiled `NativeTask`, or a decorator returning a `NativeTask`.

    Raises
    ------
    TypeError
        If `source` has an unsupported type.
    """

    def _compile_decorated(fn: Callable[..., Any]) -> NativeTask[Any, Any]:
        raw_doc = fn.__doc__
        if raw_doc is None or not raw_doc.strip():
            fn_label = getattr(fn, "__name__", repr(fn))
            msg = (
                f"@mojo_task requires Mojo source code in {fn_label}.__doc__ "
                "or an explicit source string / Path"
            )
            raise ValueError(msg)
        fenced = _MOJO_FENCE_RE.findall(raw_doc)
        mojo_source = (
            "\n\n".join(_normalize_inline_source(block) for block in fenced)
            if fenced
            else _normalize_inline_source(raw_doc)
        )
        py_name = getattr(fn, "__name__", None)
        return _compile_source_internal(
            mojo_source,
            kind=kind,
            fn_name=fn_name,
            name=name,
            preferred_fn_name=py_name if isinstance(py_name, str) else None,
        )

    if source is None:
        return _compile_decorated
    if callable(source):
        return _compile_decorated(source)
    if isinstance(source, (str, Path)):
        return compile_mojo_stage(source, kind=kind, fn_name=fn_name, name=name)

    msg = f"Unsupported source type for mojo_task: {type(source).__name__}"
    raise TypeError(msg)
