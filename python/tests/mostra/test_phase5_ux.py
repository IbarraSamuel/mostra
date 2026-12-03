"""Tests for Phase 5 UX: Mojo JIT compilation (`compile_mojo_stage`, `@mojo_task`)."""

from __future__ import annotations

import array
import concurrent.futures
import ctypes
import gc
import importlib
import importlib.util
import math
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from typing import TYPE_CHECKING, Any, cast

import mostra
import pytest
from mostra import (
    ArrowArray,
    BufferProvider,
    DLPackProvider,
    compile_mojo_stage,
    gpu_arrow_float_linear,
    gpu_arrow_float_poly,
    has_gpu,
    map_stage,
    mojo_task,
    native_arrow_float_linear,
    native_arrow_float_poly,
    native_arrow_int_linear,
    native_float_linear,
    native_int_linear,
    stream_stage,
)
from mostra.jit import (
    _LOADED_MODULE_CACHE,  # ruff: ignore[import-private-name]
)

if TYPE_CHECKING:
    from pathlib import Path


def test_compile_mojo_stage_int64_and_float64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    int_stage = compile_mojo_stage(
        """
        def _helper(v: Int64) -> Int64:
            return v * 3

        def triple_plus_two(x: Int64) -> Int64:
            return _helper(x) + 2
        """,
        kind="int64",
    )
    expected_int = 17
    assert int_stage.name == "triple_plus_two"
    assert int_stage.kind == "int"
    assert int_stage.is_gil_free is True
    assert int_stage(5) == expected_int

    flt_file = tmp_path / "float_stage.mojo"
    flt_file.write_text(
        """
def half_square(x: Float64) -> Float64:
    return 0.5 * x * x

def affine_shift(x: Float64) -> Float64:
    return x * 1.5 - 2.0
""",
        encoding="utf-8",
    )
    flt_stage = compile_mojo_stage(
        flt_file,
        kind="float64",
        fn_name="half_square",
        name="custom_half_sq",
    )
    assert flt_stage.name == "custom_half_sq"
    assert flt_stage.kind == "float"
    assert flt_stage.is_gil_free is True
    assert flt_stage(4.0) == pytest.approx(8.0)


def test_mojo_task_decorator_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    @mojo_task
    def add_forty_two(x: int) -> int:
        """Add 42 in Mojo.

        ```mojo
        def add_forty_two(x: Int64) -> Int64:
            return x + 42
        ```
        """
        _ = x
        raise NotImplementedError

    @mojo_task(kind="float64", name="poly_f64")
    def eval_poly(x: float) -> float:
        """Evaluate polynomial in Mojo.

        ```mojo
        def eval_poly(x: Float64) -> Float64:
            return x * x + 2.0 * x + 1.0
        ```
        """
        _ = x
        raise NotImplementedError

    def raw_doc_inc(x: int) -> int:
        return x

    raw_doc_inc.__doc__ = "def raw_doc_inc(x: Int64) -> Int64:\n    return x + 1\n"
    raw_task = mojo_task(raw_doc_inc)
    expected_raw = 10
    assert raw_task(9) == expected_raw

    direct = mojo_task(
        "def sub_one(x: Int64) -> Int64:\n    return x - 1",
        kind="int64",
        name="sub_one_stage",
    )

    expected_add = 50
    expected_sub = 9
    assert add_forty_two.name == "add_forty_two"
    assert add_forty_two(8) == expected_add
    assert eval_poly.name == "poly_f64"
    assert eval_poly(3.0) == pytest.approx(16.0)
    assert direct.name == "sub_one_stage"
    assert direct(10) == expected_sub


def test_jit_arrow_float64_and_arrow_int64_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    @mojo_task(kind="arrow_float64")
    def elem_scale(x: float) -> float:
        """Scale and shift elements in Mojo.

        ```mojo
        def elem_scale(x: Float64) -> Float64:
            return x * 2.5 + 1.0
        ```
        """
        _ = x
        raise NotImplementedError

    span_float = compile_mojo_stage(
        """
        from std.collections import MutSpan, Span

        def span_double(inp: Span[Float64, _], outp: MutSpan[Float64, _]):
            for i in range(len(inp)):
                outp[i] = inp[i] * 2.0
        """,
        kind="arrow_float64",
    )

    ptr_int = compile_mojo_stage(
        """
        def ptr_inc(
            in_ptr: Pointer[Int64, ImmUntrackedOrigin],
            out_ptr: Pointer[Int64, MutUntrackedOrigin],
            n: Int64,
        ) -> Int32:
            for i in range(Int(n)):
                out_ptr[unsafe_offset=i] = in_ptr[unsafe_offset=i] * 3 + 1
            return Int32(0)
        """,
        kind="arrow_int64",
    )

    assert elem_scale.kind == "arrow_float64"
    assert span_float.kind == "arrow_float64"
    assert ptr_int.kind == "arrow_int64"

    flt_in = ArrowArray([1.0, 2.0, 3.0], dtype="float64")
    flt_chain = elem_scale | span_float | native_arrow_float_linear(1.0, -0.5)
    flt_out = flt_chain(flt_in)
    assert isinstance(flt_out, ArrowArray)
    assert flt_out.to_list() == pytest.approx([6.5, 11.5, 16.5])
    assert flt_chain([]).to_list() == []

    int_in = ArrowArray([1, 2, 3, 4], dtype="int64")
    int_chain = ptr_int | native_arrow_int_linear(scale=2, bias=-1)
    int_out = int_chain(int_in)
    assert isinstance(int_out, ArrowArray)
    assert int_out.to_list() == [7, 13, 19, 25]
    assert int_chain([]).to_list() == []


def test_jit_composition_parallel_map_and_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    jit_mul2 = compile_mojo_stage(
        "def mul2(x: Int64) -> Int64:\n    return x * 2",
        kind="int64",
    )
    jit_add5 = compile_mojo_stage(
        "def add5(x: Int64) -> Int64:\n    return x + 5",
        kind="int64",
    )
    jit_to_f = compile_mojo_stage(
        "def half_f(x: Float64) -> Float64:\n    return x * 0.5",
        kind="float64",
    )

    serial_pipe = jit_mul2 | jit_add5 | native_int_linear(scale=3, bias=-1)
    expected_serial = 32
    # (4 * 2 + 5) * 3 - 1 = 38
    expected_four = 38
    assert serial_pipe(3) == expected_serial
    assert serial_pipe(4) == expected_four

    par_pipe = jit_mul2 & jit_add5
    expected_par = (14, 12)
    assert par_pipe(7) == expected_par

    float_pipe = jit_mul2 | jit_to_f | native_float_linear(scale=1.0, bias=0.25)
    assert float_pipe(5) == pytest.approx(5.25)

    inputs = [1, 2, 3, 4, 5]
    expected_mapped = [20, 26, 32, 38, 44]
    assert map_stage(serial_pipe, inputs, max_in_flight=3) == expected_mapped
    assert serial_pipe.map(inputs, max_in_flight=2) == expected_mapped
    assert list(stream_stage(serial_pipe, inputs, max_in_flight=3)) == expected_mapped
    assert list(serial_pipe.stream(inputs, max_in_flight=2)) == expected_mapped


def test_jit_disk_cache_hit_miss_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "custom_jit_cache"
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(cache_dir))

    src = "def cache_inc(x: Int64) -> Int64:\n    return x + 7"
    first = compile_mojo_stage(src, kind="int64")
    expected_first = 10
    assert first(3) == expected_first

    cached_sos = list(cache_dir.glob("_mostra_jit_*.so"))
    expected_one_artifact = 1
    assert len(cached_sos) == expected_one_artifact
    first_so = cached_sos[0]

    # Force reload from disk cache while ensuring `mojo build` is NOT invoked
    _LOADED_MODULE_CACHE.clear()
    orig_run = subprocess.run
    build_calls = 0

    def guarded_run(*args: object, **kwargs: object) -> object:
        nonlocal build_calls
        cmd = args[0] if args else kwargs.get("args", [])
        if isinstance(cmd, (list, tuple)) and "build" in cmd:
            build_calls += 1
            msg = "Unexpected mojo build on cache hit"
            raise AssertionError(msg)
        return orig_run(*cast("Any", args), **cast("Any", kwargs))

    monkeypatch.setattr(subprocess, "run", guarded_run)
    second = compile_mojo_stage(src, kind="int64", name="reloaded_inc")
    assert build_calls == 0
    assert second.name == "reloaded_inc"
    assert second(3) == expected_first

    # Different source produces a new cache artifact (cache miss)
    monkeypatch.setattr(subprocess, "run", orig_run)
    third = compile_mojo_stage(
        "def cache_inc(x: Int64) -> Int64:\n    return x + 8",
        kind="int64",
    )
    expected_third = 11
    expected_two_artifacts = 2
    assert third(3) == expected_third
    assert len(list(cache_dir.glob("_mostra_jit_*.so"))) == expected_two_artifacts

    # Removing the cached .so triggers a clean recompile
    first_so.unlink()
    _LOADED_MODULE_CACHE.clear()
    rebuilt = compile_mojo_stage(src, kind="int64")
    assert rebuilt(3) == expected_first
    assert first_so.is_file()


def test_jit_error_handling_missing_mojo_and_bad_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    # Missing mojo via shutil.which
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="mojo"):
        compile_mojo_stage("def f(x: Int64) -> Int64:\n    return x")

    monkeypatch.undo()
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="mojo"):
        compile_mojo_stage("def f(x: Int64) -> Int64:\n    return x")

    monkeypatch.undo()
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        compile_mojo_stage(tmp_path / "does_not_exist.mojo")

    with pytest.raises(FileNotFoundError):
        compile_mojo_stage(str(tmp_path / "also_missing.mojo"))

    with pytest.raises(ValueError, match="Unsupported Mojo stage kind"):
        compile_mojo_stage(
            "def f(x: Int64) -> Int64:\n    return x",
            kind=cast("Any", "bad_kind"),
        )

    with pytest.raises(ValueError, match="__doc__"):

        @mojo_task
        def _missing_doc(x: int) -> int:
            return x

    with pytest.raises(ValueError, match="Multiple top-level"):
        compile_mojo_stage(
            "def a(x: Int64) -> Int64:\n    return x\n"
            "def b(x: Int64) -> Int64:\n    return x\n"
        )

    with pytest.raises(RuntimeError, match="compilation failed"):
        compile_mojo_stage("def broken(x: Int64) -> Int64:\n    return unknown_sym")


def test_phase5_public_reexports() -> None:
    expected = {
        "BufferProvider",
        "DLPackProvider",
        "compile_mojo_stage",
        "mojo_task",
    }
    assert expected.issubset(set(mostra.__all__))
    assert mostra.compile_mojo_stage is compile_mojo_stage
    assert mostra.mojo_task is mojo_task
    assert mostra.BufferProvider is BufferProvider
    assert mostra.DLPackProvider is DLPackProvider


def test_buffer_protocol_export_and_roundtrip() -> None:
    arr_f = ArrowArray([1.5, 2.5, 3.5], dtype="float64")
    arr_i = ArrowArray([10, 20, 30], dtype="int64")
    assert isinstance(arr_f, BufferProvider)
    assert isinstance(arr_i, BufferProvider)

    # Zero-copy read via memoryview
    mv_f = memoryview(arr_f)
    try:
        expected_stride = 8
        assert mv_f.readonly is True
        assert mv_f.ndim == 1
        assert mv_f.format == "d"
        assert mv_f.shape == (3,)
        assert mv_f.strides == (expected_stride,)
        assert list(mv_f) == pytest.approx([1.5, 2.5, 3.5])

        with pytest.raises(TypeError):
            cast("Any", mv_f)[0] = 99.0

        rt_f = ArrowArray.from_buffer(mv_f)
        assert rt_f.dtype == "float64"
        assert rt_f == arr_f
    finally:
        mv_f.release()

    # Requesting a writable buffer (PyBUF_WRITABLE) on read-only ArrowArray fails
    with pytest.raises((BufferError, TypeError)):
        _ = (ctypes.c_double * 3).from_buffer(cast("Any", arr_f))

    mv_i = memoryview(arr_i)
    try:
        assert mv_i.readonly is True
        assert mv_i.format == "l"
        assert list(mv_i) == [10, 20, 30]
        rt_i = ArrowArray.from_buffer(mv_i)
        assert rt_i.dtype == "int64"
        assert rt_i == arr_i
    finally:
        mv_i.release()

    # Empty buffer round-trip
    mv_empty = memoryview(ArrowArray([], dtype="float64"))
    try:
        assert len(mv_empty) == 0
        assert ArrowArray.from_buffer(mv_empty).to_list() == []
    finally:
        mv_empty.release()


def test_buffer_protocol_array_types_and_rejection() -> None:
    # array.array('d'), array.array('f') (f32 -> f64 widening), and array.array('q')
    arr_d = array.array("d", [1.0, 2.0, 3.0])
    from_d = ArrowArray.from_buffer(arr_d)
    assert from_d.dtype == "float64"
    assert from_d.to_list() == pytest.approx([1.0, 2.0, 3.0])

    arr_f32 = array.array("f", [1.5, 2.5, 3.5])
    from_f32 = ArrowArray.from_buffer(arr_f32)
    assert from_f32.dtype == "float64"
    assert from_f32.to_list() == pytest.approx([1.5, 2.5, 3.5])

    arr_q = array.array("q", [10, -20, 30])
    from_q = ArrowArray.from_buffer(arr_q)
    assert from_q.dtype == "int64"
    assert from_q.to_list() == [10, -20, 30]
    assert ArrowArray.from_buffer(arr_q, dtype="float64").to_list() == pytest.approx([
        10.0,
        -20.0,
        30.0,
    ])

    # Rejection cases: bytearray, non-1D, non-contiguous, non-buffer
    with pytest.raises(TypeError, match="Unsupported buffer format"):
        ArrowArray.from_buffer(bytearray(b"abcd"))

    mv_2d = (
        memoryview(array.array("d", [1.0, 2.0, 3.0, 4.0]))
        .cast("B")
        .cast("d", shape=(2, 2))
    )
    try:
        with pytest.raises(ValueError, match="1D buffer"):
            ArrowArray.from_buffer(mv_2d)
    finally:
        mv_2d.release()

    mv_strided = memoryview(array.array("d", [1.0, 2.0, 3.0, 4.0]))[::2]
    try:
        with pytest.raises(ValueError, match="C-contiguous"):
            ArrowArray.from_buffer(mv_strided)
    finally:
        mv_strided.release()

    with pytest.raises(TypeError, match="buffer protocol"):
        ArrowArray.from_buffer(123)


def test_dlpack_export_import_single_consume_and_optional_libs() -> None:
    arr_f = ArrowArray([2.0, 4.0, 6.0], dtype="float64")
    arr_i = ArrowArray([5, 10, 15], dtype="int64")
    assert isinstance(arr_f, DLPackProvider)
    assert isinstance(arr_i, DLPackProvider)

    cpu_device = (1, 0)
    assert arr_f.__dlpack_device__() == cpu_device
    assert arr_i.__dlpack_device__() == cpu_device

    # Capsule export, consumption, and single-consume ('used_dltensor') guard
    cap = arr_f.__dlpack__()
    rt_f = ArrowArray.from_dlpack(cap)
    assert rt_f.dtype == "float64"
    assert rt_f == arr_f

    with pytest.raises(ValueError, match="used_dltensor"):
        ArrowArray.from_dlpack(cap)

    # Provider-level consumption, copy=True, empty array, and device validation
    assert ArrowArray.from_dlpack(arr_i) == arr_i
    cap_copy = arr_f.__dlpack__(copy=True)
    assert ArrowArray.from_dlpack(cap_copy) == arr_f
    assert ArrowArray.from_dlpack(ArrowArray([], dtype="float64")).to_list() == []

    with pytest.raises(ValueError, match="CPU DLPack device"):
        _ = arr_f.__dlpack__(dl_device=(2, 0))

    # Custom DLPackProvider wrapper delegation
    class _DLWrapper:
        def __init__(self, inner: ArrowArray[Any]) -> None:
            self._inner = inner

        def __dlpack__(  # ruff: ignore[bad-dunder-method-name]
            self, *, stream: object = None
        ) -> object:
            return self._inner.__dlpack__(stream=stream)

        def __dlpack_device__(self) -> tuple[int, int]:  # ruff: ignore[bad-dunder-method-name]
            return self._inner.__dlpack_device__()

    wrapped = _DLWrapper(arr_f)
    assert isinstance(wrapped, DLPackProvider)
    assert ArrowArray.from_dlpack(wrapped) == arr_f

    # Optional NumPy / PyTorch DLPack + Buffer Protocol interop
    if importlib.util.find_spec("numpy") is not None:
        np: Any = importlib.import_module("numpy")
        np_arr = np.array([1.0, 3.0, 5.0], dtype=np.float64)
        assert ArrowArray.from_buffer(np_arr).to_list() == pytest.approx([
            1.0,
            3.0,
            5.0,
        ])
        assert ArrowArray.from_dlpack(np_arr).to_list() == pytest.approx([
            1.0,
            3.0,
            5.0,
        ])
        np_from_mostra = np.from_dlpack(arr_f)
        assert np_from_mostra.tolist() == pytest.approx([2.0, 4.0, 6.0])

    if importlib.util.find_spec("torch") is not None:
        torch: Any = importlib.import_module("torch")
        t_cpu = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
        assert ArrowArray.from_dlpack(t_cpu).to_list() == pytest.approx([2.0, 4.0, 6.0])
        t_from_mostra = torch.from_dlpack(arr_f)
        assert t_from_mostra.tolist() == pytest.approx([2.0, 4.0, 6.0])


def test_buffer_dlpack_inputs_with_arrow_and_jit_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    @mojo_task(kind="arrow_float64")
    def jit_flt_add1(x: float) -> float:
        """Add 1.0 in Mojo.

        ```mojo
        def jit_flt_add1(x: Float64) -> Float64:
            return x + 1.0
        ```
        """
        _ = x
        raise NotImplementedError

    @mojo_task(kind="arrow_int64")
    def jit_int_mul2(x: int) -> int:
        """Multiply by 2 in Mojo.

        ```mojo
        def jit_int_mul2(x: Int64) -> Int64:
            return x * 2
        ```
        """
        _ = x
        raise NotImplementedError

    flt_pipe = jit_flt_add1 | native_arrow_float_linear(scale=2.0, bias=-0.5)
    int_pipe = jit_int_mul2 | native_arrow_int_linear(scale=3, bias=1)

    src_arr_f = ArrowArray([1.0, 2.0, 3.0], dtype="float64")
    mv_f = memoryview(src_arr_f)
    try:
        out_from_mv = flt_pipe(mv_f)
        assert isinstance(out_from_mv, ArrowArray)
        assert out_from_mv.to_list() == pytest.approx([3.5, 5.5, 7.5])
    finally:
        mv_f.release()

    arr_d = array.array("d", [1.0, 2.0, 3.0])
    arr_f32 = array.array("f", [1.0, 2.0, 3.0])
    assert flt_pipe(arr_d).to_list() == pytest.approx([3.5, 5.5, 7.5])
    assert flt_pipe(arr_f32).to_list() == pytest.approx([3.5, 5.5, 7.5])
    assert flt_pipe(ArrowArray.from_dlpack(src_arr_f)).to_list() == pytest.approx([
        3.5,
        5.5,
        7.5,
    ])

    src_arr_i = ArrowArray([1, 2, 3], dtype="int64")
    mv_i = memoryview(src_arr_i)
    try:
        out_from_mvi = int_pipe(mv_i)
        assert isinstance(out_from_mvi, ArrowArray)
        assert out_from_mvi.to_list() == [7, 13, 19]
    finally:
        mv_i.release()

    arr_q = array.array("q", [1, 2, 3])
    assert int_pipe(arr_q).to_list() == [7, 13, 19]
    assert int_pipe(ArrowArray.from_dlpack(src_arr_i)).to_list() == [7, 13, 19]


def test_buffer_dlpack_refcount_stability() -> None:
    arr_f = ArrowArray([1.5, 2.5, 3.5, 4.5], dtype="float64")
    arr_i = ArrowArray([10, 20, 30, 40], dtype="int64")
    raw_f = arr_f.raw_buffer
    raw_i = arr_i.raw_buffer

    gc.collect()
    ref_f0 = sys.getrefcount(arr_f)
    ref_rf0 = sys.getrefcount(raw_f)
    ref_i0 = sys.getrefcount(arr_i)
    ref_ri0 = sys.getrefcount(raw_i)

    cycles = 2000
    for _ in range(cycles):
        mv = memoryview(arr_f)
        rt_buf = ArrowArray.from_buffer(mv)
        mv.release()
        del mv, rt_buf

        cap = arr_f.__dlpack__()
        rt_dl = ArrowArray.from_dlpack(cap)
        del cap, rt_dl

        unconsumed = arr_f.__dlpack__()
        del unconsumed

        rt_prov = ArrowArray.from_dlpack(arr_i)
        del rt_prov

    gc.collect()
    assert sys.getrefcount(arr_f) == ref_f0
    assert sys.getrefcount(raw_f) == ref_rf0
    assert sys.getrefcount(arr_i) == ref_i0
    assert sys.getrefcount(raw_i) == ref_ri0

    for target in (arr_f, raw_f):
        with pytest.raises((BufferError, TypeError)):
            _ = (ctypes.c_double * 4).from_buffer(cast("Any", target))


def test_buffer_dlpack_boundary_dtypes_and_layouts() -> None:
    for dt, vals in (
        ("float64", []),
        ("int64", []),
        ("float64", [42.5]),
        ("int64", [-99]),
    ):
        a = ArrowArray(vals, dtype=cast("Any", dt))
        mv_a = memoryview(a)
        try:
            assert ArrowArray.from_buffer(mv_a).to_list() == vals
        finally:
            mv_a.release()
        assert ArrowArray.from_dlpack(a).to_list() == vals

    with pytest.raises(TypeError, match="Unsupported buffer format"):
        ArrowArray.from_buffer(b"12345678")

    f32_arr = array.array("f", [0.1, -0.3, 1.2345679, float("inf"), float("-inf")])
    assert ArrowArray.from_buffer(f32_arr).to_list() == list(f32_arr)
    f32_nan = array.array("f", [float("nan")])
    assert math.isnan(ArrowArray.from_buffer(f32_nan).to_list()[0])

    if importlib.util.find_spec("numpy") is not None:
        np: Any = importlib.import_module("numpy")
        for bad_dt in (np.uint8, np.bool_, np.complex128):
            bad_np = np.array([1, 2, 3], dtype=bad_dt)
            with pytest.raises(TypeError):
                ArrowArray.from_dlpack(bad_np)
            with pytest.raises(TypeError):
                ArrowArray.from_buffer(bad_np)

        np_rev = np.array([1.0, 2.0, 3.0], dtype=np.float64)[::-1]
        with pytest.raises(ValueError, match="C-contiguous"):
            ArrowArray.from_buffer(np_rev)
        with pytest.raises(ValueError, match="contiguous"):
            ArrowArray.from_dlpack(np_rev)

        np_0d = np.array(1.0, dtype=np.float64)
        with pytest.raises(ValueError, match="1D"):
            ArrowArray.from_buffer(np_0d)
        with pytest.raises(ValueError, match="1D"):
            ArrowArray.from_dlpack(np_0d)

        np_off = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)[1:]
        assert ArrowArray.from_dlpack(np_off).to_list() == pytest.approx([
            20.0,
            30.0,
            40.0,
        ])


def test_arrow_simd_reference_differential() -> None:
    f_chain = (
        native_arrow_float_linear(1.5, -2.25)
        | native_arrow_float_poly(0.5, -1.25, 0.25)
        | native_arrow_float_linear(-0.5, 3.0)
    )
    i_chain = native_arrow_int_linear(3, -7) | native_arrow_int_linear(-2, 11)
    mixed_chain = (
        native_arrow_int_linear(2, -3)
        | native_arrow_float_linear(0.5, 1.25)
        | native_arrow_float_poly(1.0, -0.5, 0.25)
    )

    def _ref_f(v: float) -> float:
        t1 = 1.5 * v - 2.25
        t2 = (0.25 * t1 - 1.25) * t1 + 0.5
        return -0.5 * t2 + 3.0

    def _ref_m(v: int) -> float:
        t1 = float(2 * v - 3) * 0.5 + 1.25
        return (0.25 * t1 - 0.5) * t1 + 1.0

    lengths = (0, 1, 3, 7, 15, 4095, 4096, 4097, 16383, 16384, 16385, 100000)
    for n in lengths:
        xs_f = [((i % 29) - 14) * 0.25 for i in range(n)]
        xs_i = [(i % 200) - 100 for i in range(n)]

        got_f = f_chain(ArrowArray(xs_f, dtype="float64")).to_list()
        assert got_f == pytest.approx([_ref_f(v) for v in xs_f], rel=1e-13, abs=1e-13)

        got_i = i_chain(ArrowArray(xs_i, dtype="int64")).to_list()
        assert got_i == [(v * 3 - 7) * (-2) + 11 for v in xs_i]

        got_m = mixed_chain(ArrowArray(xs_i, dtype="int64")).to_list()
        assert got_m == pytest.approx([_ref_m(v) for v in xs_i], rel=1e-13, abs=1e-13)


def test_arrow_simd_overflow_precision_and_nested_parallel() -> None:
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1

    assert native_arrow_int_linear(1, 10)(
        ArrowArray([i64_max - 10], dtype="int64")
    ).to_list() == [i64_max]
    with pytest.raises(OverflowError):
        native_arrow_int_linear(1, 11)(ArrowArray([i64_max - 10], dtype="int64"))

    assert native_arrow_int_linear(1, 1)(
        ArrowArray([i64_max - 1], dtype="int64")
    ).to_list() == [i64_max]
    with pytest.raises(OverflowError):
        native_arrow_int_linear(1, 2)(ArrowArray([i64_max - 1], dtype="int64"))

    zero_after = native_arrow_int_linear(1, 11) | native_arrow_int_linear(0, 5)
    with pytest.raises(OverflowError):
        zero_after(ArrowArray([0, 1, i64_max - 10], dtype="int64"))

    with pytest.raises(OverflowError):
        native_arrow_int_linear(-1, 0)(ArrowArray([i64_min], dtype="int64"))
    assert native_arrow_int_linear(-1, -1)(
        ArrowArray([i64_min], dtype="int64")
    ).to_list() == [i64_max]

    with pytest.raises(OverflowError):
        (native_arrow_int_linear(2, 0) | native_arrow_float_linear(0.5, 0.0))(
            ArrowArray([i64_max // 2 + 1], dtype="int64")
        )

    tail_ovf = [0] * 19999 + [i64_max - 5]
    with pytest.raises(OverflowError):
        (native_arrow_int_linear(1, 6) | native_arrow_int_linear(0, 1))(
            ArrowArray(tail_ovf, dtype="int64")
        )

    big_in = ArrowArray([float(i % 100) * 0.1 for i in range(20000)], dtype="float64")
    fan8 = (
        native_arrow_float_linear(1.0, 1.0)
        & native_arrow_float_linear(2.0, 2.0)
        & native_arrow_float_linear(3.0, 3.0)
        & native_arrow_float_linear(4.0, 4.0)
        & native_arrow_float_linear(5.0, 5.0)
        & native_arrow_float_linear(6.0, 6.0)
        & native_arrow_float_linear(7.0, 7.0)
        & native_arrow_float_linear(8.0, 8.0)
    )
    res_fan8 = fan8(big_in)
    expected_fan_branches = 8
    assert isinstance(res_fan8, tuple)
    assert len(res_fan8) == expected_fan_branches
    assert res_fan8[7].to_list()[:3] == pytest.approx([8.0, 8.8, 9.6])


def test_jit_kind_file_invalidation_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSTRA_CACHE_DIR", str(tmp_path))

    src = "def jit_dual(x: Int64) -> Int64:\n    return x * 5 + 1\n"
    st_scalar = compile_mojo_stage(src, kind="int64")
    st_arrow = compile_mojo_stage(src, kind="arrow_int64")
    expected_scalar = 16
    assert st_scalar(3) == expected_scalar
    assert st_arrow([1, 2, 3]).to_list() == [6, 11, 16]

    mojo_file = tmp_path / "mutable_stage.mojo"
    mojo_file.write_text(
        "def m_fn(x: Int64) -> Int64:\n    return x + 1\n", encoding="utf-8"
    )
    v1 = compile_mojo_stage(mojo_file, kind="int64")
    expected_v1 = 11
    assert v1(10) == expected_v1

    mojo_file.write_text(
        "def m_fn(x: Int64) -> Int64:\n    return x + 100\n", encoding="utf-8"
    )
    v2 = compile_mojo_stage(mojo_file, kind="int64")
    expected_v2 = 110
    assert v2(10) == expected_v2
    assert v1(10) == expected_v1

    _LOADED_MODULE_CACHE.clear()
    conc_src = "def conc_sq(x: Int64) -> Int64:\n    return x * x + 2\n"

    def _compile_worker(tid: int) -> list[int]:
        st = compile_mojo_stage(conc_src, kind="int64")
        return [int(st(i)) for i in range(tid, tid + 8)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_compile_worker, t) for t in range(4)]
        for t, fut in enumerate(futs):
            assert fut.result() == [i * i + 2 for i in range(t, t + 8)]


def test_gpu_pooling_and_concurrency() -> None:
    if not has_gpu():
        return

    gpu_f = gpu_arrow_float_linear(1.5, -2.0) | gpu_arrow_float_poly(0.5, 1.25, -0.25)
    cpu_f = native_arrow_float_linear(1.5, -2.0) | native_arrow_float_poly(
        0.5, 1.25, -0.25
    )

    for n in (100_000, 3, 50_000):
        xs = [((i % 23) - 11) * 0.25 for i in range(n)]
        arr = ArrowArray(xs, dtype="float64")
        got_g = gpu_f(arr).to_list()
        got_c = cpu_f(arr).to_list()
        assert len(got_g) == n
        assert got_g == pytest.approx(got_c, rel=1e-4, abs=1e-4)

    def _gpu_worker(tid: int) -> None:
        xs_w = [float((i + tid) % 13) * 0.2 for i in range(4096)]
        x_w = ArrowArray(xs_w, dtype="float64")
        assert gpu_f(x_w).to_list() == pytest.approx(
            cpu_f(x_w).to_list(), rel=1e-4, abs=1e-4
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_gpu_worker, t) for t in range(8)]
        for fut in futs:
            fut.result()


def test_gpu_long_chain_and_device_dlpack() -> None:
    if not has_gpu():
        return

    g_pipe: Any = None
    c_pipe: Any = None
    for j in range(20):
        gs = (
            gpu_arrow_float_linear(0.95, 0.05)
            if j % 2 == 0
            else gpu_arrow_float_poly(0.02, 0.9, 0.05)
        )
        cs = (
            native_arrow_float_linear(0.95, 0.05)
            if j % 2 == 0
            else native_arrow_float_poly(0.02, 0.9, 0.05)
        )
        g_pipe = gs if g_pipe is None else (g_pipe | gs)
        c_pipe = cs if c_pipe is None else (c_pipe | cs)
    x_long = ArrowArray([((i % 19) - 9) * 0.1 for i in range(4099)], dtype="float64")
    assert g_pipe(x_long).to_list() == pytest.approx(
        c_pipe(x_long).to_list(), rel=1e-4, abs=1e-4
    )

    if (
        importlib.util.find_spec("max.driver") is not None
        and importlib.util.find_spec("numpy") is not None
    ):
        md: Any = importlib.import_module("max.driver")
        np: Any = importlib.import_module("numpy")
        acc = md.Accelerator()
        dev_in = md.Buffer.from_numpy(
            np.array([0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        ).to(acc)
        dev_out = g_pipe(dev_in)
        assert dev_out.__dlpack_device__() == dev_in.__dlpack_device__()
        assert ArrowArray.from_dlpack(dev_out).to_list() == pytest.approx(
            c_pipe(ArrowArray([0.5, -0.5, 1.0, -1.0], dtype="float64")).to_list(),
            rel=1e-4,
            abs=1e-4,
        )


def test_gpu_backend_registration_consistency() -> None:
    avail = has_gpu()
    registered = mostra.mojo_mostra._is_gpu_backend_registered()  # ruff: ignore[private-member-access]
    if avail:
        assert registered is True
    with pytest.raises(Exception, match="PyCapsule"):
        mostra.mojo_mostra._register_gpu_backend_capsule("not-a-capsule")  # ruff: ignore[private-member-access]
