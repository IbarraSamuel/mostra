"""Tests and microbenchmark for `ParSpanStage`, `SimdKernel`, and `FusedSimd`."""

from std.benchmark import keep
from std.collections import MutSpan, Span
from std.math import abs
from std.testing import TestSuite, assert_equal, assert_true
from std.time import perf_counter_ns

from mostra._internal.work_stealing import WorkStealingPool
from mostra.executors import (
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline import ComposableStage, Fn
from mostra.pipeline.combinators import map_stage
from mostra.pipeline.span_par import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    FusedSimd,
    LinearSimd,
    ParSpanStage,
    ScaleSimd,
    SimdFn,
    SimdKernel,
    fused_simd,
    par_span,
)


@fieldwise_init
struct _OffsetAbsSimd(Copyable, Movable, SimdKernel):
    """Custom `SimdKernel` without `__or__` to test `fused_simd(...)` directly."""

    comptime dtype: DType = .float64
    comptime out_dtype: DType = .float64

    var offset: Float64

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        var shifted = v + self.offset
        return abs(shifted)


def _square_f64[
    width: Int
](v: SIMD[.float64, width]) -> SIMD[.float64, width]:
    return v * v


def _scalar_four_stage_f64(x: Float64) -> Float64:
    # Matches: LinearSimd(1.25, -3.5) | ScaleSimd(0.5) | BiasSimd(2.0) | ClampSimd(-50.0, 50.0)
    var s1 = x * 1.25 + (-3.5)
    var s2 = s1 * 0.5
    var s3 = s2 + 2.0
    if s3 < -50.0:
        return -50.0
    if s3 > 50.0:
        return 50.0
    return s3


def _scalar_four_stage_fn(x: Float64) -> Float64:
    return _scalar_four_stage_f64(x)


def _sum_f64_list(items: List[Float64]) -> Float64:
    var total: Float64 = 0.0
    for i in range(len(items)):
        total += items[i]
    return total


def _dot_pair_sum(pair: Tuple[List[Float64], List[Float64]]) -> Float64:
    var n = min(len(pair[0]), len(pair[1]))
    var total: Float64 = 0.0
    for i in range(n):
        total += pair[0][i] + pair[1][i]
    return total


def _make_f64_data(n: Int) -> List[Float64]:
    var out = List[Float64](capacity=n)
    for i in range(n):
        out.append(Float64(i % 251) * 0.75 - 40.0)
    return out^


def _assert_close_f64(got: Float64, expected: Float64) raises:
    assert_true(abs(got - expected) <= 1e-12)


def test_empty_spans_and_lists() raises:
    var k = ScaleSimd[.float64](2.0) | BiasSimd[.float64](1.0)
    var stage = par_span(k.copy())

    var empty_in = List[Float64]()
    var empty_out = List[Float64]()
    stage.apply_spans(Span(empty_in), MutSpan(empty_out))
    assert_equal(len(empty_out), 0)

    var seq = SequentialExecutor()
    var ws = WorkStealingExecutor()
    var bounded = BoundedExecutor(2)
    var tracer = TracingExecutor()

    stage.run_spans_with(seq, Span(empty_in), MutSpan(empty_out))
    stage.run_spans_with(ws, Span(empty_in), MutSpan(empty_out))
    stage.run_spans_with(bounded, Span(empty_in), MutSpan(empty_out))
    stage.run_spans_with(tracer, Span(empty_in), MutSpan(empty_out))
    assert_equal(len(tracer.spans), 1)

    var list_out = stage(empty_in)
    assert_equal(len(list_out), 0)
    var list_traced = stage.run_with(tracer, empty_in)
    assert_equal(len(list_traced), 0)
    assert_equal(len(tracer.spans), 2)


def test_tail_lengths_and_tile_boundaries() raises:
    var lengths: List[Int] = [0, 1, 3, 7, 17, 63, 64, 65, 4095, 4097, 100_000]
    var k4 = (
        LinearSimd[.float64](1.25, -3.5)
        | ScaleSimd[.float64](0.5)
        | BiasSimd[.float64](2.0)
        | ClampSimd[.float64](-50.0, 50.0)
    )
    var default_tiled = par_span(k4.copy())
    # Prime tile_size exercises unaligned tile boundaries & tail vectorization.
    var small_tiled = par_span(k4.copy(), tile_size=17)

    for idx in range(len(lengths)):
        var n = lengths[idx]
        var inp = _make_f64_data(n)

        var out_def = List[Float64](length=n, fill=0.0)
        default_tiled.apply_spans(Span(inp), MutSpan(out_def))

        var out_small = List[Float64](length=n, fill=0.0)
        small_tiled.apply_spans(Span(inp), MutSpan(out_small))

        var out_stage = small_tiled(inp)
        assert_equal(len(out_stage), n)

        for i in range(n):
            var expected = _scalar_four_stage_f64(inp[i])
            _assert_close_f64(out_def[i], expected)
            _assert_close_f64(out_small[i], expected)
            _assert_close_f64(out_stage[i], expected)


def test_fused_4_stage_chains_and_heterogeneous_dtypes() raises:
    # 1. Float32 4-stage chain with SimdFn + LinearSimd + ScaleSimd + ClampSimd
    var k_f32 = (
        ScaleSimd[.float32](1.5)
        | BiasSimd[.float32](-2.0)
        | LinearSimd[.float32](2.0, 0.25)
        | ClampSimd[.float32](-20.0, 20.0)
    )
    var stage_f32 = par_span(k_f32^, tile_size=63)
    var in_f32 = List[Float32](capacity=137)
    for i in range(137):
        in_f32.append(Float32(i) * 0.25 - 10.0)
    var out_f32 = stage_f32(in_f32)
    assert_equal(len(out_f32), 137)
    for i in range(137):
        var x = in_f32[i]
        var ref_val = ((x * Float32(1.5) - Float32(2.0)) * Float32(2.0) + Float32(0.25))
        if ref_val < Float32(-20.0):
            ref_val = Float32(-20.0)
        elif ref_val > Float32(20.0):
            ref_val = Float32(20.0)
        assert_true(abs(out_f32[i] - ref_val) <= 1e-5)

    # 2. Heterogeneous 4-stage chain: Int32 -> CastSimd -> SimdFn[_square_f64] -> Scale -> Bias
    var k_mixed = (
        CastSimd[.int32, .float64]()
        | SimdFn[_square_f64]()
        | ScaleSimd[.float64](0.5)
        | BiasSimd[.float64](1.0)
    )
    var stage_mixed = par_span(k_mixed^, tile_size=13)
    var in_i32 = List[Int32](capacity=73)
    for i in range(73):
        in_i32.append(Int32(i - 36))
    var out_mixed = List[Float64](length=73, fill=0.0)
    stage_mixed.apply_spans(Span(in_i32), MutSpan(out_mixed))
    for i in range(73):
        var d = Float64(in_i32[i])
        var expected = (d * d) * 0.5 + 1.0
        _assert_close_f64(out_mixed[i], expected)

    # 3. Custom SimdKernel fused via `fused_simd(...)` + `|`
    var custom_chain = fused_simd(
        ScaleSimd[.float64](2.0), _OffsetAbsSimd(-5.0)
    ) | BiasSimd[.float64](3.0) | SimdFn[_square_f64]()
    var custom_stage = par_span(custom_chain^, tile_size=19)
    var in_c = _make_f64_data(101)
    var out_c = custom_stage(in_c)
    assert_equal(len(out_c), 101)
    for i in range(101):
        var t = abs(in_c[i] * 2.0 - 5.0) + 3.0
        _assert_close_f64(out_c[i], t * t)


def test_zero_copy_spans_across_all_executors() raises:
    var n = 20_503
    var inp = _make_f64_data(n)
    var k = (
        LinearSimd[.float64](1.25, -3.5)
        | ScaleSimd[.float64](0.5)
        | BiasSimd[.float64](2.0)
        | ClampSimd[.float64](-50.0, 50.0)
    )
    var stage = par_span(k^, tile_size=1024)

    var out_ws = List[Float64](length=n, fill=0.0)
    var out_seq = List[Float64](length=n, fill=0.0)
    var out_b1 = List[Float64](length=n, fill=0.0)
    var out_b3 = List[Float64](length=n, fill=0.0)
    var out_tr = List[Float64](length=n, fill=0.0)

    var ws = WorkStealingExecutor()
    var seq = SequentialExecutor()
    var b1 = BoundedExecutor(1)
    var b3 = BoundedExecutor(3)
    var tracer = TracingExecutor()

    stage.run_spans_with(ws, Span(inp), MutSpan(out_ws))
    stage.run_spans_with(seq, Span(inp), MutSpan(out_seq))
    stage.run_spans_with(b1, Span(inp), MutSpan(out_b1))
    stage.run_spans_with(b3, Span(inp), MutSpan(out_b3))
    stage.run_spans_with(tracer, Span(inp), MutSpan(out_tr))

    assert_equal(len(tracer.spans), 1)
    assert_true(tracer.spans[0].duration_ns() >= 0)

    for i in range(n):
        var expected = _scalar_four_stage_f64(inp[i])
        _assert_close_f64(out_ws[i], expected)
        _assert_close_f64(out_seq[i], expected)
        _assert_close_f64(out_b1[i], expected)
        _assert_close_f64(out_b3[i], expected)
        _assert_close_f64(out_tr[i], expected)

    # Verify zero-copy subspan write with guard bands (no OOB writes).
    var guarded = List[Float64](length=n + 16, fill=-9999.0)
    var guarded_span = MutSpan(guarded)[8 : n + 8]
    stage.apply_spans(Span(inp), guarded_span)
    for i in range(8):
        _assert_close_f64(guarded[i], -9999.0)
        _assert_close_f64(guarded[n + 8 + i], -9999.0)
    for i in range(n):
        _assert_close_f64(guarded[8 + i], _scalar_four_stage_f64(inp[i]))


def test_composable_stage_pipe_and_parallel_fanout() raises:
    var p1 = par_span(
        ScaleSimd[.float64](2.0) | BiasSimd[.float64](1.0), tile_size=1024
    )
    var p2 = par_span(
        LinearSimd[.float64](-0.5, 4.0) | ClampSimd[.float64](-10.0, 10.0),
        tile_size=1024,
    )
    var sum_stage = Fn(_sum_f64_list)
    var merge_stage = Fn(_dot_pair_sum)

    var seq_pipe = p1 | sum_stage
    var fanout_pipe = (p1 & p2) | merge_stage

    var n = 10_005
    var inp = _make_f64_data(n)

    var expected_p1: Float64 = 0.0
    var expected_both: Float64 = 0.0
    for i in range(n):
        var v1 = inp[i] * 2.0 + 1.0
        var v2 = inp[i] * (-0.5) + 4.0
        if v2 < -10.0:
            v2 = -10.0
        elif v2 > 10.0:
            v2 = 10.0
        expected_p1 += v1
        expected_both += v1 + v2

    _assert_close_f64(seq_pipe(inp), expected_p1)
    _assert_close_f64(fanout_pipe(inp), expected_both)

    var seq = SequentialExecutor()
    var bounded = BoundedExecutor(2)
    var tracer = TracingExecutor()

    _assert_close_f64(fanout_pipe.run_with(seq, inp), expected_both)
    _assert_close_f64(fanout_pipe.run_with(bounded, inp), expected_both)
    _assert_close_f64(fanout_pipe.run_with(tracer, inp), expected_both)
    assert_true(len(tracer.spans) >= 3)


def _f64_s1(x: Float64) -> Float64:
    return x * 1.25 + (-3.5)


def _f64_s2(x: Float64) -> Float64:
    return x * 0.5


def _f64_s3(x: Float64) -> Float64:
    return x + 2.0


def _f64_s4(x: Float64) -> Float64:
    if x < -50.0:
        return -50.0
    if x > 50.0:
        return 50.0
    return x


def test_microbenchmark_fused_par_span_vs_scalar_map() raises:
    comptime N = 200_000
    var inp = _make_f64_data(N)

    var fused_stage = par_span(
        LinearSimd[.float64](1.25, -3.5)
        | ScaleSimd[.float64](0.5)
        | BiasSimd[.float64](2.0)
        | ClampSimd[.float64](-50.0, 50.0),
        tile_size=4096,
    )
    var scalar_fn = Fn(_scalar_four_stage_fn)
    var scalar_map = map_stage(scalar_fn, grain_size=4096)

    var fn1 = Fn(_f64_s1)
    var fn2 = Fn(_f64_s2)
    var fn3 = Fn(_f64_s3)
    var fn4 = Fn(_f64_s4)
    var m1 = map_stage(fn1, grain_size=4096)
    var m2 = map_stage(fn2, grain_size=4096)
    var m3 = map_stage(fn3, grain_size=4096)
    var m4 = map_stage(fn4, grain_size=4096)
    var four_map = m1 | m2 | m3 | m4

    # Warmup paths (also initializes WorkStealingPool once).
    var warm_simd = List[Float64](length=N, fill=0.0)
    fused_stage.apply_spans(Span(inp), MutSpan(warm_simd))
    var warm_map = scalar_map(inp)
    var warm_four_map = four_map(inp)
    _assert_close_f64(warm_simd[0], warm_map[0])
    _assert_close_f64(warm_simd[N - 1], warm_four_map[N - 1])

    var t0 = perf_counter_ns()
    var simd_out = List[Float64](length=N, fill=0.0)
    for _ in range(5):
        fused_stage.apply_spans(Span(inp), MutSpan(simd_out))
    var simd_ns = perf_counter_ns() - t0
    keep(simd_out)

    var t1 = perf_counter_ns()
    var map_acc: Float64 = 0.0
    for _ in range(5):
        var res = scalar_map(inp)
        map_acc += res[0]
    var map_ns = perf_counter_ns() - t1
    keep(map_acc)

    var t2 = perf_counter_ns()
    var four_acc: Float64 = 0.0
    for _ in range(5):
        var res = four_map(inp)
        four_acc += res[0]
    var four_ns = perf_counter_ns() - t2
    keep(four_acc)

    var simd_ms = Float64(simd_ns) / 1_000_000.0
    var map_ms = Float64(map_ns) / 1_000_000.0
    var four_ms = Float64(four_ns) / 1_000_000.0
    var speedup_1 = map_ms / simd_ms if simd_ms > 0.0 else 0.0
    var speedup_4 = four_ms / simd_ms if simd_ms > 0.0 else 0.0
    print(
        "[bench] 4-stage fused ParSpanStage (200k x 5):",
        simd_ms,
        "ms | 1x scalar Map:",
        map_ms,
        "ms (",
        speedup_1,
        "x) | 4-stage Map:",
        four_ms,
        "ms (",
        speedup_4,
        "x)",
    )
    assert_true(simd_ns > 0 and map_ns > 0 and four_ns > 0)


def _check_diff_f32(sizes: List[Int], tile_sz: Int) raises:
    var k = (
        LinearSimd[.float32](1.25, -3.5)
        | ScaleSimd[.float32](0.5)
        | BiasSimd[.float32](2.0)
        | ClampSimd[.float32](-50.0, 50.0)
    )
    var st = par_span(k^, tile_size=tile_sz)
    for idx in range(len(sizes)):
        var n = sizes[idx]
        var inp = List[Float32](capacity=n)
        for i in range(n):
            inp.append(Float32(i % 257) * Float32(0.75) - Float32(60.0))
        var outp = List[Float32](length=n, fill=0.0)
        st.apply_spans(Span(inp), MutSpan(outp))
        for i in range(n):
            var x = inp[i]
            var ref_v = (
                x * Float32(1.25) + Float32(-3.5)
            ) * Float32(0.5) + Float32(2.0)
            if ref_v < Float32(-50.0):
                ref_v = Float32(-50.0)
            elif ref_v > Float32(50.0):
                ref_v = Float32(50.0)
            assert_true(abs(outp[i] - ref_v) <= Float32(1e-5))


def _check_diff_f64(sizes: List[Int], tile_sz: Int) raises:
    var k = (
        LinearSimd[.float64](1.25, -3.5)
        | ScaleSimd[.float64](0.5)
        | BiasSimd[.float64](2.0)
        | ClampSimd[.float64](-50.0, 50.0)
    )
    var st = par_span(k^, tile_size=tile_sz)
    for idx in range(len(sizes)):
        var n = sizes[idx]
        var inp = List[Float64](capacity=n)
        for i in range(n):
            inp.append(Float64(i % 257) * 0.75 - 60.0)
        var outp = List[Float64](length=n, fill=0.0)
        st.apply_spans(Span(inp), MutSpan(outp))
        for i in range(n):
            _assert_close_f64(outp[i], _scalar_four_stage_f64(inp[i]))


def _check_diff_i32(sizes: List[Int], tile_sz: Int) raises:
    var k = (
        LinearSimd[.int32](3, -7)
        | ScaleSimd[.int32](2)
        | BiasSimd[.int32](5)
        | ClampSimd[.int32](-100, 100)
    )
    var st = par_span(k^, tile_size=tile_sz)
    for idx in range(len(sizes)):
        var n = sizes[idx]
        var inp = List[Int32](capacity=n)
        for i in range(n):
            inp.append(Int32((i % 97) - 48))
        var outp = List[Int32](length=n, fill=0)
        st.apply_spans(Span(inp), MutSpan(outp))
        for i in range(n):
            var x = inp[i]
            var ref_v = (x * Int32(3) + Int32(-7)) * Int32(2) + Int32(5)
            if ref_v < Int32(-100):
                ref_v = Int32(-100)
            elif ref_v > Int32(100):
                ref_v = Int32(100)
            assert_equal(outp[i], ref_v)


def _check_diff_i64_and_casts(sizes: List[Int], tile_sz: Int) raises:
    var k_i64 = (
        LinearSimd[.int64](5, 11)
        | ScaleSimd[.int64](3)
        | BiasSimd[.int64](-4)
        | ClampSimd[.int64](-200, 200)
    )
    var st_i64 = par_span(k_i64^, tile_size=tile_sz)

    var k_cast_i32_f64 = (
        LinearSimd[.int32](2, 1)
        | CastSimd[.int32, .float64]()
        | ScaleSimd[.float64](0.5)
        | ClampSimd[.float64](-20.0, 20.0)
    )
    var st_cast1 = par_span(k_cast_i32_f64^, tile_size=tile_sz)

    var k_cast_i64_f32 = (
        LinearSimd[.int64](2, -3)
        | CastSimd[.int64, .float32]()
        | ScaleSimd[.float32](0.25)
        | BiasSimd[.float32](1.5)
    )
    var st_cast2 = par_span(k_cast_i64_f32^, tile_size=tile_sz)

    var k_cast_f64_f32 = ScaleSimd[.float64](1.5) | CastSimd[.float64, .float32]()
    var st_cast3 = par_span(k_cast_f64_f32^, tile_size=tile_sz)

    for idx in range(len(sizes)):
        var n = sizes[idx]
        var in64 = List[Int64](capacity=n)
        var in32 = List[Int32](capacity=n)
        var inf64 = List[Float64](capacity=n)
        for i in range(n):
            in64.append(Int64((i % 83) - 40))
            in32.append(Int32((i % 83) - 40))
            inf64.append(Float64(i % 83) * 0.25 - 10.0)

        var out64 = List[Int64](length=n, fill=0)
        st_i64.apply_spans(Span(in64), MutSpan(out64))

        var out_c1 = List[Float64](length=n, fill=0.0)
        st_cast1.apply_spans(Span(in32), MutSpan(out_c1))

        var out_c2 = List[Float32](length=n, fill=0.0)
        st_cast2.apply_spans(Span(in64), MutSpan(out_c2))

        var out_c3 = List[Float32](length=n, fill=0.0)
        st_cast3.apply_spans(Span(inf64), MutSpan(out_c3))

        for i in range(n):
            var r64 = (in64[i] * Int64(5) + Int64(11)) * Int64(3) + Int64(-4)
            if r64 < Int64(-200):
                r64 = Int64(-200)
            elif r64 > Int64(200):
                r64 = Int64(200)
            assert_equal(out64[i], r64)

            var rc1 = Float64(in32[i] * Int32(2) + Int32(1)) * 0.5
            if rc1 < -20.0:
                rc1 = -20.0
            elif rc1 > 20.0:
                rc1 = 20.0
            _assert_close_f64(out_c1[i], rc1)

            var rc2 = (
                Float32(in64[i] * Int64(2) + Int64(-3)) * Float32(0.25)
                + Float32(1.5)
            )
            assert_true(abs(out_c2[i] - rc2) <= Float32(1e-5))

            assert_true(
                abs(out_c3[i] - Float32(inf64[i] * 1.5)) <= Float32(1e-5)
            )


def test_four_stage_fused_differential_all_dtypes_and_prime_tiles() raises:
    var sizes = List[Int]()
    for s in range(0, 130):
        sizes.append(s)
    sizes.append(4095)
    sizes.append(4096)
    sizes.append(4097)

    for tile_sz in [13, 127]:
        _check_diff_f32(sizes, tile_sz)
        _check_diff_f64(sizes, tile_sz)
        _check_diff_i32(sizes, tile_sz)
        _check_diff_i64_and_casts(sizes, tile_sz)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
