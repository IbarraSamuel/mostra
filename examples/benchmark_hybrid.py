# ruff: ignore[implicit-namespace-package]
"""Benchmark: Mostra v2 Microbenchmarks & Hybrid GIL-Free Mojo Parallelism.

Run from the repository root after building `mojo_mostra.so`:

    uv run python examples/benchmark_hybrid.py
"""

from __future__ import annotations

import array
import asyncio
import importlib
import importlib.util
import time
from typing import TYPE_CHECKING, Any

from mostra import (
    ArrowArray,
    TracingExecutor,
    arun,
    gpu_arrow_float_linear,
    gpu_arrow_float_poly,
    has_gpu,
    map_stage,
    map_task,
    native_arrow_float_linear,
    native_arrow_float_poly,
    native_arrow_int_linear,
    native_cpu_work,
    native_int_linear,
    runtime_info,
    stream_stage,
    task,
    timeout,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mostra.graph import FnTask, SerTaskGroup
    from mostra.native import NativeTask


def _py_mix(x: int, iterations: int) -> int:
    state = (x ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    for _ in range(iterations):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 29
    return state & 0x7FFFFFFFFFFFFFFF


def _time_fn(fn: Callable[[], object], repeats: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        _ = fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _bench_us(fn: Callable[[], object], iters: int = 2_000, warmup: int = 100) -> float:
    for _ in range(warmup):
        _ = fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    return (time.perf_counter() - t0) * 1_000_000.0 / iters


def _run_dispatch_microbenchmarks(
    n1: NativeTask[int, int],
    n_ser4: SerTaskGroup[int, int],
    py1: FnTask[int, int],
    py_ser4: SerTaskGroup[int, int],
) -> None:
    n_par4 = n1 & n1 & n1 & n1
    py_par4 = py1 & py1 & py1 & py1
    t_n1 = _bench_us(lambda: n1(10), 10_000)
    t_n_ser4 = _bench_us(lambda: n_ser4(10), 5_000)
    t_n_par4 = _bench_us(lambda: n_par4(10), 2_000)
    print(
        f"  NativeStage direct:     {t_n1:8.2f} us/call\n"
        f"  NativeStage serial 4x:  {t_n_ser4:8.2f} us/call\n"
        f"  NativeStage parallel 4: {t_n_par4:8.2f} us/call"
    )
    t_py1 = _bench_us(lambda: py1(10), 10_000)
    t_py_ser4 = _bench_us(lambda: py_ser4(10), 5_000)
    t_py_par4 = _bench_us(lambda: py_par4(10), 1_000)
    print(
        f"  PyTask direct:          {t_py1:8.2f} us/call\n"
        f"  PyTask serial 4x:       {t_py_ser4:8.2f} us/call\n"
        f"  PyTask parallel 4:      {t_py_par4:8.2f} us/call"
    )


def _run_tracing_and_async_microbenchmarks(
    n_ser4: SerTaskGroup[int, int], py_ser4: SerTaskGroup[int, int]
) -> None:
    tracer_py = TracingExecutor(sequential=False)
    tracer_nat = TracingExecutor(sequential=False)

    def _run_traced_py() -> object:
        tracer_py.clear()
        return tracer_py.run(py_ser4, 10)

    def _run_traced_nat() -> object:
        tracer_nat.clear()
        return tracer_nat.run(n_ser4, 10)

    t_tr_py = _bench_us(_run_traced_py, 2_000, 50)
    t_tr_nat = _bench_us(_run_traced_nat, 2_000, 50)
    print(
        f"  TracingExecutor(py4):   {t_tr_py:8.2f} us/call\n"
        f"  TracingExecutor(nat4):  {t_tr_nat:8.2f} us/call"
    )

    async def _bench_arun() -> tuple[float, float]:
        for _ in range(50):
            await arun(n_ser4, 10)
            await arun(py_ser4, 10)
        n_iters = 1_000
        t0 = time.perf_counter()
        for _ in range(n_iters):
            await arun(n_ser4, 10)
        us_nat = (time.perf_counter() - t0) * 1_000_000.0 / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            await arun(py_ser4, 10)
        us_py = (time.perf_counter() - t0) * 1_000_000.0 / n_iters
        return (us_nat, us_py)

    us_arun_nat, us_arun_py = asyncio.run(_bench_arun())
    print(
        f"  arun(native ser4):      {us_arun_nat:8.2f} us/call\n"
        f"  arun(py ser4):          {us_arun_py:8.2f} us/call"
    )


def _run_microbenchmarks() -> None:
    print("\n--- Low-Latency Dispatch Microbenchmarks (us/call) ---")

    n1 = native_int_linear(scale=2, bias=1, name="n1")
    n_ser4 = n1 | n1 | n1 | n1

    @task
    def py1(x: int) -> int:
        return x * 2 + 1

    py_ser4 = py1 | py1 | py1 | py1
    _run_dispatch_microbenchmarks(n1, n_ser4, py1, py_ser4)

    items64 = list(range(64))
    py_map64 = map_task(py1, max_concurrency=4)
    native_map64 = map_task(n_ser4, max_concurrency=4)
    t_py_map = _bench_us(lambda: py_map64(items64), 200, 10)
    t_nat_map = _bench_us(lambda: native_map64(items64), 500, 20)
    t_map_stage = _bench_us(
        lambda: map_stage(n_ser4, items64, max_in_flight=4), 500, 20
    )
    t_stream64 = _bench_us(
        lambda: list(stream_stage(py1, items64, max_in_flight=4)), 100, 5
    )
    print(
        f"  MapTask(py, 64, c=4):   {t_py_map:8.2f} us/call\n"
        f"  MapTask(nat4, 64, c=4): {t_nat_map:8.2f} us/call\n"
        f"  map_stage(nat4, 64):    {t_map_stage:8.2f} us/call\n"
        f"  stream_stage(py, 64):   {t_stream64:8.2f} us/call"
    )

    to_py = timeout(py1, seconds=5.0)
    t_to = _bench_us(lambda: to_py(10), 2_000, 50)
    print(f"  TimeoutTask(py1, 5s):   {t_to:8.2f} us/call")

    _run_tracing_and_async_microbenchmarks(n_ser4, py_ser4)


def _py_float_chain4(xs: list[float]) -> list[float]:
    out: list[float] = []
    append = out.append
    for x in xs:
        v1 = 1.5 * x + 0.25
        v2 = (0.25 * v1 - 0.5) * v1 + 1.0
        v3 = 0.5 * v2 + 2.0
        append(1.25 * v3 - 1.0)
    return out


def _py_int_chain4(xs: list[int]) -> list[int]:
    out: list[int] = []
    append = out.append
    for x in xs:
        v1 = 2 * x + 1
        v2 = 3 * v1 - 2
        v3 = v2 + 7
        append(2 * v3 + 5)
    return out


def _run_arrow_float_cpu_benchmark(n_elems: int) -> None:
    raw_floats = [float(i % 100) * 0.1 for i in range(n_elems)]
    arr_f = ArrowArray(raw_floats, dtype="float64")
    buf_d = array.array("d", raw_floats)

    f_chain = (
        native_arrow_float_linear(scale=1.5, bias=0.25, use_gpu=False, name="f1")
        | native_arrow_float_poly(c0=1.0, c1=-0.5, c2=0.25, use_gpu=False, name="f2")
        | native_arrow_float_linear(scale=0.5, bias=2.0, use_gpu=False, name="f3")
        | native_arrow_float_linear(scale=1.25, bias=-1.0, use_gpu=False, name="f4")
    )

    t_py_f = _time_fn(lambda: _py_float_chain4(raw_floats), repeats=2, warmup=1)
    t_arr_f = _time_fn(lambda: f_chain(arr_f), repeats=5, warmup=2)
    t_buf_f = _time_fn(lambda: f_chain(buf_d), repeats=5, warmup=2)
    mv_f = memoryview(arr_f)
    try:
        t_mv_f = _time_fn(lambda: f_chain(mv_f), repeats=5, warmup=2)
    finally:
        mv_f.release()
    print(
        f"\n[1M-Element Fused 4-Stage Float64 CPU Chain ({n_elems:,} elems)]\n"
        f"  Python scalar loop:       {t_py_f * 1000:7.2f} ms\n"
        f"  ArrowArray SIMD+MT:       {t_arr_f * 1000:7.2f} ms "
        f"({t_py_f / t_arr_f:.2f}x speedup)\n"
        f"  Buffer (array.array 'd'): {t_buf_f * 1000:7.2f} ms "
        f"({t_py_f / t_buf_f:.2f}x speedup)\n"
        f"  Buffer (memoryview):      {t_mv_f * 1000:7.2f} ms "
        f"({t_py_f / t_mv_f:.2f}x speedup)"
    )

    if importlib.util.find_spec("numpy") is not None:
        np: Any = importlib.import_module("numpy")
        np_arr = np.asarray(buf_d, dtype=np.float64)
        t_np_f = _time_fn(lambda: f_chain(np_arr), repeats=5, warmup=2)
        print(
            f"  NumPy ndarray zero-copy:  {t_np_f * 1000:7.2f} ms "
            f"({t_py_f / t_np_f:.2f}x speedup)"
        )


def _run_arrow_int_cpu_benchmark(n_elems: int) -> None:
    raw_ints = [i % 1000 for i in range(n_elems)]
    arr_i = ArrowArray(raw_ints, dtype="int64")
    buf_q = array.array("q", raw_ints)
    i_chain = (
        native_arrow_int_linear(scale=2, bias=1, use_gpu=False, name="i1")
        | native_arrow_int_linear(scale=3, bias=-2, use_gpu=False, name="i2")
        | native_arrow_int_linear(scale=1, bias=7, use_gpu=False, name="i3")
        | native_arrow_int_linear(scale=2, bias=5, use_gpu=False, name="i4")
    )
    t_py_i = _time_fn(lambda: _py_int_chain4(raw_ints), repeats=2, warmup=1)
    t_arr_i = _time_fn(lambda: i_chain(arr_i), repeats=5, warmup=2)
    t_buf_i = _time_fn(lambda: i_chain(buf_q), repeats=5, warmup=2)
    print(
        f"\n[1M-Element Fused 4-Stage Int64 CPU Chain ({n_elems:,} elems)]\n"
        f"  Python scalar loop:       {t_py_i * 1000:7.2f} ms\n"
        f"  ArrowArray SIMD+MT:       {t_arr_i * 1000:7.2f} ms "
        f"({t_py_i / t_arr_i:.2f}x speedup)\n"
        f"  Buffer (array.array 'q'): {t_buf_i * 1000:7.2f} ms "
        f"({t_py_i / t_buf_i:.2f}x speedup)"
    )


def _run_arrow_cpu_benchmarks() -> None:
    n_elems = 1_000_000
    _run_arrow_float_cpu_benchmark(n_elems)
    _run_arrow_int_cpu_benchmark(n_elems)


def _run_gpu_benchmarks() -> None:
    print("\n[1M-Element GPU Fused Chain & Cached DeviceContext Benchmark]")
    if not has_gpu():
        print("  Skipped: no supported GPU accelerator active on this host.")
        return

    n_elems = 1_000_000
    arr_f = ArrowArray([float(i % 100) * 0.1 for i in range(n_elems)], dtype="float64")
    cpu_chain = (
        native_arrow_float_linear(scale=1.5, bias=0.25, use_gpu=False, name="c1")
        | native_arrow_float_poly(c0=1.0, c1=-0.5, c2=0.25, use_gpu=False, name="c2")
        | native_arrow_float_linear(scale=0.5, bias=2.0, use_gpu=False, name="c3")
    )
    gpu_chain = (
        gpu_arrow_float_linear(scale=1.5, bias=0.25, name="g1")
        | gpu_arrow_float_poly(c0=1.0, c1=-0.5, c2=0.25, name="g2")
        | gpu_arrow_float_linear(scale=0.5, bias=2.0, name="g3")
    )

    t_cold0 = time.perf_counter()
    _ = gpu_chain(arr_f)
    t_cold = time.perf_counter() - t_cold0

    t_gpu_steady = _time_fn(lambda: gpu_chain(arr_f), repeats=5, warmup=2)
    t_cpu_steady = _time_fn(lambda: cpu_chain(arr_f), repeats=5, warmup=2)

    n_rep = 20
    t_rep0 = time.perf_counter()
    for _ in range(n_rep):
        _ = gpu_chain(arr_f)
    t_rep_mean = (time.perf_counter() - t_rep0) / n_rep

    print(
        f"  CPU 3-stage fused ({n_elems:,}): {t_cpu_steady * 1000:7.2f} ms\n"
        f"  GPU first call (init):        {t_cold * 1000:7.2f} ms\n"
        f"  GPU steady single-kernel:     {t_gpu_steady * 1000:7.2f} ms "
        f"({t_cpu_steady / t_gpu_steady:.2f}x vs CPU)\n"
        f"  GPU repeated {n_rep}x mean:       {t_rep_mean * 1000:7.2f} ms/call "
        "(cached DeviceContext + pooled buffers)"
    )


def main() -> None:
    info = runtime_info()
    print("=== Mostra v2 Performance & Hybrid Parallelism Benchmark ===")
    print(
        f"Python {info.python_version} | GIL enabled: {info.gil_enabled} | "
        f"CPUs: {info.cpu_count} | Native GIL-free: {info.native_gil_free} | "
        f"GPU: {info.gpu_available} | Backend: {info.backend} "
        f"(workers={info.pool_workers})"
    )

    _run_microbenchmarks()
    _run_arrow_cpu_benchmarks()
    _run_gpu_benchmarks()

    # 1. Pure Python CPU-bound work (4 branches)
    py_iters = 200_000

    @task
    def py_branch(x: int) -> int:
        return _py_mix(x, py_iters)

    py_par4 = py_branch & py_branch & py_branch & py_branch
    t_py_seq = _time_fn(lambda: tuple(py_branch(42) for _ in range(4)))
    t_py_par = _time_fn(lambda: py_par4(42))
    print(
        f"\n[Pure Python 4x {py_iters:,} iters]\n"
        f"  Sequential:    {t_py_seq * 1000:7.2f} ms\n"
        f"  TaskGroup (&): {t_py_par * 1000:7.2f} ms "
        f"({t_py_seq / t_py_par:.2f}x speedup)"
    )

    # 2. GIL-free Mojo NativeStage CPU-bound work (4 branches)
    native_iters = 5_000_000
    mojo_branch = native_cpu_work(native_iters, name="mix_5m")
    mojo_par4 = mojo_branch & mojo_branch & mojo_branch & mojo_branch
    t_mojo_seq = _time_fn(lambda: tuple(mojo_branch(42) for _ in range(4)))
    t_mojo_par = _time_fn(lambda: mojo_par4(42))
    print(
        f"\n[GIL-Free Mojo NativeStage 4x {native_iters:,} iters]\n"
        f"  Sequential:    {t_mojo_seq * 1000:7.2f} ms\n"
        f"  TaskGroup (&): {t_mojo_par * 1000:7.2f} ms "
        f"({t_mojo_seq / t_mojo_par:.2f}x speedup)"
    )

    # 3. Streaming & batch execution with bounded backpressure
    batch = list(range(32))
    batch_stage = native_cpu_work(1_000_000, name="mix_1m")
    t_stream_seq = _time_fn(
        lambda: list(batch_stage.stream(batch, max_in_flight=1)), repeats=2
    )
    t_stream_par = _time_fn(
        lambda: list(batch_stage.stream(batch, max_in_flight=4, ordered=False)),
        repeats=2,
    )
    t_map_par = _time_fn(
        lambda: batch_stage.map(batch, max_in_flight=4),
        repeats=2,
    )
    print(
        f"\n[Batch / Streaming 32 items x 1,000,000 iters]\n"
        f"  stream(max_in_flight=1): {t_stream_seq * 1000:7.2f} ms\n"
        f"  stream(max_in_flight=4): {t_stream_par * 1000:7.2f} ms "
        f"({t_stream_seq / t_stream_par:.2f}x speedup)\n"
        f"  map(max_in_flight=4):    {t_map_par * 1000:7.2f} ms "
        f"({t_stream_seq / t_map_par:.2f}x speedup)"
    )


if __name__ == "__main__":
    main()
